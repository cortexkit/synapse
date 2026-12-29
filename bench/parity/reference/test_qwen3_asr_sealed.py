"""Offline checks for the installed windowed reference and its engine profile."""

import unittest

from qwen3_asr_corpus import expand
from qwen3_asr_reference import sha256
from qwen3_asr_run_checks import check_case, check_termination
from run_qwen3_asr_windows import HERE, OLD, load, trace_path


class SealedTeacher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus_path = HERE / "qwen3-asr-corpus.json"
        cls.corpus = expand(load(cls.corpus_path))
        cls.reference = load(OLD / "reference.json")
        cls.profile = load(HERE / "qwen3-asr-quant-profile.json")

    def test_registered_reference_and_quant_profile_bind_the_same_corpus(self):
        index = load(HERE.parent / "fixtures/index.json")
        entry = index["qwen3-asr-1.7b.ref-v1.transformers-4.57.6.seed-0"]
        self.assertEqual(entry["sha256"], sha256(OLD / "reference.json"))
        self.assertEqual(self.reference["corpus_sha256"], sha256(self.corpus_path))
        self.assertEqual(self.profile["corpus_sha256"], self.reference["corpus_sha256"])
        self.assertEqual(self.profile["tau"], 0.1)
        self.assertEqual(self.profile["bias_limit"], 100)

    def test_all_windowed_case_receipts_and_quant_coverage(self):
        cases = self.corpus["cases"]
        ids = {case["id"] for case in cases}
        self.assertEqual(len(ids), 185)
        self.assertEqual(ids, set(self.reference["cases"]))
        self.assertEqual(ids, {p.stem for p in (OLD / "traces").glob("*.json")})
        self.assertEqual(set(self.profile["fixture_counts"]), ids - {"over-limit"})
        copied = self.corpus["copied_trace_ids"]
        self.assertEqual(len(copied), 71)
        self.assertEqual(self.reference["historical_trace_ids"], copied)
        for case in cases:
            id = case["id"]
            receipt = self.reference["cases"][id]
            path = trace_path(OLD / "traces", case)
            self.assertEqual(receipt["bytes"], path.stat().st_size, id)
            self.assertEqual(receipt["sha256"], sha256(path), id)
            trace = load(path)
            check_case(trace, case)
            if not case.get("refusal"):
                check_termination(trace)
                if id in copied:
                    self.assertLessEqual(trace["mel_frames"], 800, id)
                    self.assertNotEqual(trace["corpus_sha256"], self.reference["corpus_sha256"], id)
                else:
                    self.assertEqual(trace["corpus_sha256"], self.reference["corpus_sha256"], id)
        proof = self.reference["single_window_proof"]
        self.assertIn(proof["id"], copied)
        self.assertEqual(proof["historical_trace_sha256"], self.reference["cases"][proof["id"]]["sha256"])


if __name__ == "__main__":
    unittest.main()
