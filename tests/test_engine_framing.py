"""Chat-template framing for agent and summarizer prompts.

Regression context: pilot v8 sent every prompt raw, the instruct model
continued the instruction as text, and the summarizer degenerated into
repetition with and without agent cache, so the KV-transfer gate
measured nothing. Prompts must go through the chat template, and the
summarizer frame must split cleanly around the concatenated agent
caches.
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from avenia_swarm.engine import LatentEngine


class FakeTokenizer:
    chat_template = "fake"

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        text = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
        for message in messages:
            text += f"<|im_start|>{message['role']}\n{message['content']}<|im_end|>\n"
        if add_generation_prompt:
            text += "<|im_start|>assistant\n"
        return text


def make_engine(tokenizer):
    engine = object.__new__(LatentEngine)
    engine.config = SimpleNamespace(model=SimpleNamespace(layers=2))
    engine.tokenizer = tokenizer
    return engine


class TestFraming(unittest.TestCase):
    def test_chat_text_uses_template(self):
        engine = make_engine(FakeTokenizer())
        framed = engine._chat_text("hello")
        self.assertIn("<|im_start|>user\nhello<|im_end|>", framed)
        self.assertTrue(framed.endswith("<|im_start|>assistant\n"))

    def test_summarizer_frame_splits_around_agent_caches(self):
        engine = make_engine(FakeTokenizer())
        head, tail = engine._summarizer_frame("PROBLEM", "TAIL")
        self.assertIn("<|im_start|>user\nPROBLEM\n", head)
        self.assertNotIn("<|im_end|>", head.split("PROBLEM")[1])
        self.assertEqual(
            tail, "\nTAIL<|im_end|>\n<|im_start|>assistant\n"
        )

    def test_no_think_prefills_closed_empty_think_block(self):
        # v9 sanity burned its whole budget inside <think>; the tail
        # must open the assistant turn with think already closed.
        engine = make_engine(FakeTokenizer())
        _, tail = engine._summarizer_frame("PROBLEM", "TAIL", no_think=True)
        self.assertTrue(
            tail.endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
            )
        )

    def test_answer_prefill_forces_opening_after_empty_think(self):
        # v11: probe budget was spent on preamble; the assistant turn
        # must end with the forced answer opening, think already closed.
        engine = make_engine(FakeTokenizer())
        _, tail = engine._summarizer_frame(
            "PROBLEM", "TAIL", no_think=True,
            assistant_prefill="The calibration constant is",
        )
        self.assertTrue(
            tail.endswith(
                "<|im_start|>assistant\n<think>\n\n</think>\n\n"
                "The calibration constant is"
            )
        )

    def test_code_prefill_opens_function_body(self):
        engine = make_engine(FakeTokenizer())
        _, tail = engine._summarizer_frame(
            "PROBLEM", "TAIL", no_think=True,
            assistant_prefill="```python\ndef solve(n):",
        )
        self.assertTrue(tail.endswith("```python\ndef solve(n):"))
        self.assertIn("</think>", tail)

    def test_default_frame_has_no_think_prefill(self):
        engine = make_engine(FakeTokenizer())
        _, tail = engine._summarizer_frame("PROBLEM", "TAIL")
        self.assertNotIn("<think>", tail)

    def test_no_template_falls_back_to_raw(self):
        engine = make_engine(SimpleNamespace(chat_template=None))
        self.assertEqual(engine._chat_text("hello"), "hello")
        self.assertEqual(engine._summarizer_frame("P", "T"), ("P", "T"))

class TestInsertionModes(unittest.TestCase):
    def test_unknown_insertion_mode_rejected(self):
        engine = make_engine(FakeTokenizer())
        with self.assertRaises(ValueError):
            engine.run_summarizer("P", [], "T", None, insertion="sideways")

    def test_relocation_fails_loudly_without_model_inv_freq(self):
        # v13: relocation defaults to the model inv_freq buffer and
        # must never silently fall back to config rope_theta (v12:
        # config theta 10000 vs model theta ~1,000,000).
        engine = make_engine(FakeTokenizer())
        engine.model = SimpleNamespace(
            config=SimpleNamespace(rope_theta=10000.0), model=None)
        with self.assertRaises(RuntimeError):
            engine._relocate(object(), delta=10)
        # Zero delta is identity and needs no frequencies.
        sentinel = object()
        self.assertIs(engine._relocate(sentinel, delta=0), sentinel)

    def test_rope_audit_without_model_buffer(self):
        engine = make_engine(FakeTokenizer())
        engine.model = SimpleNamespace(
            config=SimpleNamespace(rope_theta=1000000.0), model=None)
        audit = engine.rope_audit()
        self.assertEqual(audit["config_rope_theta"], 1000000.0)
        self.assertFalse(audit["model_inv_freq_present"])


if __name__ == "__main__":
    unittest.main()
