"""Latent engine: agents that reason in KV-cache space, summarizer that
crosses them over.

Torch and Transformers are imported lazily so the pure-Python core
(config, archive, novelty, latent_math) stays importable and testable
without a GPU stack. This module runs on the Kaggle T4 backend:
FP16, SDPA attention, explicit cache control.

Design notes, following SwarmEvolve (arXiv:2611.08483):

- An agent prefills its prompt (problem + focus + one parent program with
  feedback), then takes ``latent_steps`` steps feeding its own mapped
  hidden state back as the next input embedding. No text is decoded.
- The agent's whole KV cache, prompt plus latent positions, is its
  message. The summarizer's cache is built by concatenating the problem
  cache, each kept agent's cache (keys relocated by the running offset),
  then prefilling parent programs and the summarizer instruction on top.
- Agents run sequentially in the pilot. Batching all agents of a round
  into one padded forward (the paper runs 450 at once) is a Phase 2
  optimization, gated on pilot correctness.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .config import SwarmConfig, SwarmType
from .latent_math import alignment_matrix

if TYPE_CHECKING:  # pragma: no cover
    import torch


@dataclass
class AgentResult:
    mean_hidden: np.ndarray
    last_hidden: np.ndarray
    hidden_norms: list[float]
    cache: list[tuple]  # per layer: (keys, values), each (1, kv_heads, seq, head_dim)
    prompt_tokens: int
    seconds: float


@dataclass
class SummarizerResult:
    text: str
    new_tokens: int
    cache_tokens: int
    seconds: float


@dataclass
class LatentEngine:
    config: SwarmConfig
    model: object = field(repr=False)
    tokenizer: object = field(repr=False)
    device: str = "cuda"
    _wa: object = field(default=None, repr=False)
    _gamma: float = 0.0

    @classmethod
    def load(cls, config: SwarmConfig, device: str = "cuda") -> "LatentEngine":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.model.name)
        model = AutoModelForCausalLM.from_pretrained(
            config.model.name,
            dtype=torch.float16,
            attn_implementation="sdpa",
        ).to(device)
        model.eval()
        engine = cls(config=config, model=model, tokenizer=tokenizer, device=device)
        engine._fit_alignment()
        return engine

    # -- alignment -----------------------------------------------------

    def _fit_alignment(self) -> None:
        import torch

        embed = self.model.get_input_embeddings().weight.detach()
        lm_head = self.model.get_output_embeddings().weight.detach()
        wa, gamma = alignment_matrix(
            embed.float().cpu().numpy(),
            lm_head.float().cpu().numpy(),
        )
        self._wa = torch.from_numpy(wa).to(self.device, dtype=torch.float16)
        self._gamma = gamma

    # -- cache helpers -------------------------------------------------

    @property
    def rope_theta(self) -> float:
        cfg = self.model.config
        return float(getattr(cfg, "rope_theta", 10000.0))

    def model_inv_freq(self):
        """The model's own RoPE inv_freq buffer, or None.

        Pilot v12 audit: relocation read rope_theta from the config
        with a silent 10000.0 default and never checked it against
        the rotary embedding the model actually uses. If transformers
        moved theta (rope_parameters) or the model ships a different
        theta, relocated keys are rotated by the wrong angles and
        become unreadable. The buffer is the ground truth.
        """
        for holder in (getattr(self.model, "model", None), self.model):
            rotary = getattr(holder, "rotary_emb", None)
            inv = getattr(rotary, "inv_freq", None)
            if inv is not None:
                return inv.detach()
        return None

    def rope_audit(self) -> dict:
        inv = self.model_inv_freq()
        audit = {"config_rope_theta": self.rope_theta,
                 "model_inv_freq_present": inv is not None}
        if inv is not None and inv.numel() > 1:
            head_dim = int(inv.numel()) * 2
            audit["model_inv_freq_head"] = [float(x) for x in inv[:4]]
            audit["model_theta_derived"] = float(
                inv[1].float() ** (-head_dim / 2)
            )
        return audit

    def _cache_to_layers(self, cache) -> list[tuple]:
        layers = []
        for layer in range(self.config.model.layers):
            cache_layers = getattr(cache, "layers", None)
            if cache_layers is not None:
                # Current transformers DynamicCache: per-layer objects
                # with .keys/.values, no key_cache list, not subscriptable
                # into (keys, values) tuples. This is the shape Kaggle's
                # transformers returns; the old branches below never see it.
                layer_obj = cache_layers[layer]
                keys = getattr(layer_obj, "keys", None)
                if keys is None:
                    keys = getattr(layer_obj, "key_cache", None)
                values = getattr(layer_obj, "values", None)
                if values is None:
                    values = getattr(layer_obj, "value_cache", None)
                layers.append((keys, values))
            elif hasattr(cache, "key_cache"):  # older DynamicCache
                layers.append((cache.key_cache[layer], cache.value_cache[layer]))
            else:  # legacy tuple of (keys, values)
                layers.append((cache[layer][0], cache[layer][1]))
        return [(k.detach(), v.detach()) for k, v in layers]

    def _layers_to_cache(self, layers: list[tuple]):
        from transformers import DynamicCache

        try:
            # Current transformers pre-creates per-layer slots from the
            # model config; without it update() has no layer to write to.
            cache = DynamicCache(config=self.model.config)
        except TypeError:
            cache = DynamicCache()
        for idx, (keys, values) in enumerate(layers):
            cache.update(keys, values, idx)
        return cache

    def _relocate(self, keys, delta: int, inv_freq=None):
        """Rotate cached keys by delta positions (torch twin of
        latent_math.relocate_keys, whose identity is unit-tested).

        Pilot v12 proved the root cause of the v8-v11 KV failures:
        config rope_theta read 10000 while the model's own rotary
        buffer encodes theta ~1,000,000, so keys rotated by config
        frequencies were unreadable. Relocation therefore always
        uses the model's own inv_freq buffer by default; an explicit
        ``inv_freq`` argument still overrides for diagnostics. If
        the buffer is unavailable this fails loudly instead of
        silently falling back to a config theta."""
        if delta == 0:
            return keys
        if inv_freq is None:
            inv_freq = self.model_inv_freq()
        if inv_freq is None:
            raise RuntimeError(
                "model inv_freq buffer unavailable; refusing to "
                "relocate KV cache keys with config rope_theta "
                "(pilot v12: config theta was 100x off the model)"
            )
        import torch

        head_dim = keys.shape[-1]
        inv_freq = inv_freq.to(device=keys.device, dtype=torch.float32)
        angles = delta * inv_freq
        emb = torch.cat([angles, angles], dim=-1)
        cos = emb.cos().to(keys.dtype)
        sin = emb.sin().to(keys.dtype)
        half = head_dim // 2
        rotated_half = torch.cat([-keys[..., half:], keys[..., :half]], dim=-1)
        return keys * cos + rotated_half * sin

    # -- prompt framing --------------------------------------------------
    # The pilot v8 summarizer degenerated into repetition in both cache
    # conditions: every prompt was sent raw, so the instruct model treated
    # the instruction as text to continue instead of a command. All prompts
    # now go through the tokenizer's chat template when it has one.

    def _chat_text(self, user_text: str) -> str:
        apply = getattr(self.tokenizer, "apply_chat_template", None)
        if apply is None or not getattr(self.tokenizer, "chat_template", None):
            return user_text
        return apply(
            [{"role": "user", "content": user_text}],
            tokenize=False,
            add_generation_prompt=True,
        )

    def _encode(self, text: str):
        return self.tokenizer(text, return_tensors="pt").input_ids.to(self.device)

    # Pilot v9: the reasoning model spent the whole sanity budget inside
    # its <think> block and never reached code. Prefilling an empty,
    # already-closed think block at the start of the assistant turn is
    # the standard no-think switch for Qwen-style templates.
    NO_THINK_PREFILL = "<think>\n\n</think>\n\n"

    def _summarizer_frame(
        self,
        problem: str,
        tail_prompt: str,
        no_think: bool = False,
        assistant_prefill: str = "",
    ) -> tuple[str, str]:
        """Split a chat-framed summarizer prompt around the agent caches.

        Head opens the user turn with the problem; agent caches are
        concatenated after it; tail carries the instruction, closes the
        user turn, and opens the assistant turn for decoding. With
        ``no_think`` the assistant turn opens with a prefilled empty
        think block so decoding starts at the answer itself.
        ``assistant_prefill`` (pilot v11) forces the answer's opening
        words after the think block: v10's 16-token probe was spent on
        answer preamble in every condition, so the forced opening makes
        the generated tokens carry the measured content directly.
        """
        framed = self._chat_text(problem)
        marker = "<|im_end|>"
        if marker in framed and problem in framed:
            head = framed.split(problem)[0] + problem + "\n"
            tail = f"\n{tail_prompt}{marker}\n<|im_start|>assistant\n"
            if no_think:
                tail += self.NO_THINK_PREFILL
            tail += assistant_prefill
            return head, tail
        return problem, tail_prompt

    # -- agent ---------------------------------------------------------

    def run_agent(self, prompt: str, latent_steps: int | None = None) -> AgentResult:
        import torch

        steps = self.config.latent_steps if latent_steps is None else latent_steps
        started = time.perf_counter()
        ids = self._encode(self._chat_text(prompt))
        with torch.no_grad():
            out = self.model.model(input_ids=ids, use_cache=True)
            cache = out.past_key_values
            hidden = out.last_hidden_state[0, -1]
            hidden_sum = torch.zeros_like(hidden, dtype=torch.float32)
            norms: list[float] = []
            position = ids.shape[1]
            for _ in range(steps):
                mapped = self._wa @ hidden
                norm = mapped.float().norm()
                if not torch.isfinite(norm) or norm == 0:
                    raise ValueError("latent hidden state collapsed or diverged")
                next_emb = (self._gamma * mapped / norm.to(mapped.dtype)).view(1, 1, -1)
                out = self.model.model(
                    inputs_embeds=next_emb,
                    past_key_values=cache,
                    position_ids=torch.tensor([[position]], device=self.device),
                    use_cache=True,
                )
                cache = out.past_key_values
                hidden = out.last_hidden_state[0, -1]
                hidden_sum += hidden.float()
                norms.append(float(hidden.float().norm()))
                position += 1
        return AgentResult(
            mean_hidden=(hidden_sum / max(steps, 1)).cpu().numpy(),
            last_hidden=hidden.float().cpu().numpy(),
            hidden_norms=norms,
            cache=self._cache_to_layers(cache),
            prompt_tokens=int(ids.shape[1]),
            seconds=time.perf_counter() - started,
        )

    # -- summarizer ----------------------------------------------------

    def run_summarizer(
        self,
        problem: str,
        agents: list[AgentResult],
        tail_prompt: str,
        swarm_type: SwarmType,
        max_new_tokens: int | None = None,
        seed: int = 0,
        temperature: float | None = None,
        no_think: bool = False,
        assistant_prefill: str = "",
        insertion: str = "mid",
    ) -> SummarizerResult:
        """Concatenate problem cache + relocated agent caches, prefill the
        tail (parent programs + instruction), then decode one program.

        ``insertion``:
        - "mid": production path, agent caches spliced after the
          problem inside the user turn, keys relocated by the
          running offset with the model's own inv_freq buffer
          (pilot v12 root-cause fix, default since v13);
        - "mid_no_relocate": same splice, offset zero (diagnostic);
        - "prefix": agent caches first at their original positions,
          head prefilled on top at continuing position_ids
          (diagnostic).
        Tail and decode position_ids always continue after
        head + inserted cache (audited correct in v11 code).
        """
        if insertion not in ("mid", "mid_no_relocate", "prefix"):
            raise ValueError(f"unknown insertion mode {insertion!r}")
        import torch

        started = time.perf_counter()
        max_new = max_new_tokens or self.config.summarizer_max_new_tokens
        head_text, tail_text = self._summarizer_frame(
            problem, tail_prompt, no_think=no_think,
            assistant_prefill=assistant_prefill,
        )
        with torch.no_grad():
            problem_ids = self._encode(head_text)
            if insertion == "prefix" and agents:
                layers = [(k, v) for k, v in agents[0].cache]
                offset = int(agents[0].cache[0][0].shape[2])
                for agent in agents[1:]:
                    layers = [
                        (torch.cat([k, self._relocate(ak, offset)], dim=2),
                         torch.cat([v, av], dim=2))
                        for (k, v), (ak, av) in zip(layers, agent.cache)
                    ]
                    offset += agent.cache[0][0].shape[2]
                head_len = int(problem_ids.shape[1])
                head_cache = self._layers_to_cache(layers)
                out = self.model.model(
                    input_ids=problem_ids,
                    past_key_values=head_cache,
                    position_ids=torch.arange(
                        offset, offset + head_len, device=self.device
                    ).unsqueeze(0),
                    use_cache=True,
                )
                layers = self._cache_to_layers(out.past_key_values)
                offset += head_len
            else:
                out = self.model.model(input_ids=problem_ids, use_cache=True)
                layers = self._cache_to_layers(out.past_key_values)
                offset = int(problem_ids.shape[1])
                for agent in agents:
                    delta = 0 if insertion == "mid_no_relocate" else offset
                    layers = [
                        (torch.cat(
                            [keys, self._relocate(a_keys, delta)],
                            dim=2),
                         torch.cat([values, a_values], dim=2))
                        for (keys, values), (a_keys, a_values)
                        in zip(layers, agent.cache)
                    ]
                    offset += agent.cache[0][0].shape[2]

            cache = self._layers_to_cache(layers)
            tail_ids = self._encode(tail_text)
            tail_len = int(tail_ids.shape[1])
            positions = torch.arange(offset, offset + tail_len, device=self.device).unsqueeze(0)
            out = self.model(
                input_ids=tail_ids,
                past_key_values=cache,
                position_ids=positions,
                use_cache=True,
            )
            cache = out.past_key_values
            offset += tail_len
            cache_tokens = offset

            generator = torch.Generator(device=self.device).manual_seed(seed)
            if temperature is None:
                temperature = self.config.summarizer_temperature(swarm_type)
            generated: list[int] = []
            logits = out.logits[0, -1]
            eos = self.tokenizer.eos_token_id
            for _ in range(max_new):
                token = self._sample(logits, temperature, generator)
                if token == eos:
                    break
                generated.append(token)
                out = self.model(
                    input_ids=torch.tensor([[token]], device=self.device),
                    past_key_values=cache,
                    position_ids=torch.tensor([[offset]], device=self.device),
                    use_cache=True,
                )
                cache = out.past_key_values
                logits = out.logits[0, -1]
                offset += 1

        return SummarizerResult(
            text=self.tokenizer.decode(generated, skip_special_tokens=True),
            new_tokens=len(generated),
            cache_tokens=cache_tokens,
            seconds=time.perf_counter() - started,
        )

    def _sample(self, logits, temperature: float, generator) -> int:
        import torch

        if temperature <= 0:
            return int(torch.argmax(logits))
        scaled = logits.float() / temperature
        top_k = self.config.summarizer_top_k
        if top_k:
            threshold = torch.topk(scaled, min(top_k, scaled.shape[-1])).values[-1]
            scaled = scaled.masked_fill(scaled < threshold, float("-inf"))
        probs = torch.softmax(scaled, dim=-1)
        # top-p nucleus filter
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumulative = torch.cumsum(sorted_probs, dim=-1)
        keep = cumulative - sorted_probs < self.config.summarizer_top_p
        sorted_probs = sorted_probs * keep
        sorted_probs = sorted_probs / sorted_probs.sum()
        choice = torch.multinomial(sorted_probs, 1, generator=generator)
        return int(sorted_idx[choice])
