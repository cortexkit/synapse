"""Offline checks for the public corpus, immutable pins and fail-closed seals."""

import json
from pathlib import Path
import tempfile
import unittest

from qwen3_asr_corpus import audio_tokens, compact, expand, max_new_tokens, occurs
from qwen3_asr_reference import artifact, canonical, merged_tensor_index, model_pin
from run_qwen3_asr_windows import verify_tensor

HERE = Path(__file__).resolve().parent


class CorpusRules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.corpus = expand(json.loads((HERE / "qwen3-asr-corpus.json").read_text()))

    def test_audio_length_helper_chunk_boundaries(self):
        for frames, expected in [(0, 0), (1, 1), (8, 1), (9, 2), (99, 13),
                                 (100, 13), (101, 14), (137, 18), (800, 104), (57000, 7410)]:
            self.assertEqual(audio_tokens(frames), expected)
        with self.assertRaises(ValueError):
            audio_tokens(-1)

    def test_shared_parakeet_speech_keeps_its_audio_hashes(self):
        original = json.loads((HERE / "parakeet-corpus.json").read_text())
        by_id = {c["id"]: c for c in self.corpus["cases"]}
        shared = 0
        for case in original["cases"]:
            if case["id"] in by_id:
                for field in ("audio_sha256", "ground_truth", "sample_count"):
                    self.assertEqual(by_id[case["id"]][field], case[field])
                shared += 1
        self.assertEqual(shared, 109)

    def test_earnings_name_conditions_share_scored_names_and_audio(self):
        rows = [c for c in self.corpus["cases"] if c["split"] == "earnings22-test-200"]
        listed = {row["source_row"]: row for row in rows if row["terms"]}
        unlisted = {row["source_row"]: row for row in rows if not row["terms"]}
        self.assertEqual(len(rows), 20)
        self.assertEqual(len(listed), 10)
        self.assertEqual(listed.keys(), unlisted.keys())
        for key, row in listed.items():
            self.assertEqual(len(row["terms"]), 30)
            for field in ("vocabulary", "audio_sha256", "ground_truth"):
                self.assertEqual(row[field], unlisted[key][field])
            self.assertFalse(any(occurs(t, row["ground_truth"]) for t in row["padding_terms"]))

    def test_probes_are_balanced_and_the_list_contains_only_one_spoken_name(self):
        cases = self.corpus["cases"]
        for split in ("near-silence", "noise", "single-name"):
            self.assertEqual(sum(c["split"] == split for c in cases), 5)
        for row in (c for c in cases if c["split"] == "single-name"):
            self.assertEqual(row["terms"][0], row["noun"])
            self.assertFalse(any(occurs(t, row["ground_truth"]) for t in row["terms"][1:]))

    def test_long_form_references_are_whole_utterances_not_repeated_audio(self):
        for row in (c for c in self.corpus["cases"] if c["split"] == "long-form"):
            self.assertIn(row["sample_count"], (120 * 16000, 300 * 16000, 570 * 16000))
            self.assertEqual(row["ground_truth"], " ".join(p["ground_truth"] for p in row["parts"]))
            self.assertEqual(sum(p["sample_count"] for p in row["parts"]) + row["trailing_silence_samples"], row["sample_count"])
            ids = [p["utterance_id"] for p in row["parts"]]
            self.assertEqual(ids, sorted(set(ids)))

    def test_compact_manifest_is_lossless(self):
        self.assertEqual(expand(compact(self.corpus)), self.corpus)

    def test_generation_cap_helper_keeps_the_additive_short_clip_allowance(self):
        self.assertEqual(max_new_tokens(9600000), 3664)
        self.assertEqual(max_new_tokens(16001), 71)

    def test_pinned_reference_identity_and_all_artifact_hashes_present(self):
        pin = model_pin()
        self.assertEqual(pin["hf_revision"], "7278e1e70fe206f11671096ffdd38061171dd6e5")
        self.assertEqual(pin["operation"], "transcribe")
        self.assertEqual(len(pin["files"]), 10)
        for key in ("checkpoint_digest", "tokenizer_digest"):
            self.assertRegex(pin[key], r"^sha256:[a-f0-9]{64}$")
        self.assertEqual(len(pin["files"]["model-00001-of-00002.safetensors"]), 64)


class Seals(unittest.TestCase):
    def test_external_tensor_seals_detect_tampering_and_path_escape(self):
        with tempfile.TemporaryDirectory(dir=HERE.parent) as directory:
            root = Path(directory)
            receipt = artifact(root, b"\0" * 16, "ignored", True)
            path = verify_tensor(root, receipt)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "tensor receipt differs"):
                verify_tensor(root, receipt)
            with self.assertRaisesRegex(ValueError, "invalid content-addressed tensor path"):
                verify_tensor(root, {**receipt, "cache_path": "../outside"})

    def test_sharded_header_merge_is_canonical_and_refuses_duplicate_tensors(self):
        a, b = {"a": {"shape": [2]}}, {"b": {"shape": [3]}}
        self.assertEqual(canonical(merged_tensor_index([b, a])), b'{"a":{"shape":[2]},"b":{"shape":[3]}}')
        with self.assertRaisesRegex(ValueError, "duplicate tensor"):
            merged_tensor_index([a, a])

if __name__ == "__main__":
    unittest.main()
