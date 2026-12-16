"""Check release scoring against the frozen FP32 corpus, without inference."""

import tempfile
from pathlib import Path
import unittest

import qwen_asr_inputs as inputs


class PublicScoring(unittest.TestCase):
    def test_fp32_list_tier_counts_match_sealed_measurements(self):
        cases = [row for row in inputs.cases() if not row.get("refusal")]
        texts = {row["id"]: {"served": inputs.baseline(row)["text"], "direct": "", "graded": inputs.baseline(row)["text"]} for row in cases}
        probe = next(row for row in cases if row["split"] == "near-silence")
        texts[probe["id"]]["direct"] = probe["terms"][0]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            inputs.dump(path / "texts.json", texts)
            inputs.score(path / "names.json", path / "texts.json")
            result = inputs.load(path / "names.json")
        profile = inputs.load(inputs.PARITY / "reference/qwen3-asr-quant-profile.json")
        expected = {key: value["fp32"] for key, value in profile["quality"]["measurements"].items()
                    if key.startswith("earnings/")}
        self.assertEqual(set(result["names"]), set(expected))
        for key, sealed in expected.items():
            measured = result["names"][key]["engine"]
            self.assertEqual(measured, {k: sealed[k] for k in ("hits", "occurrences", "false")})
        self.assertEqual(result["control_pairs"], 1200)
        self.assertEqual(result["forbidden_name_probes"], 1)
        # The FP32 reference says each single-name probe's own noun; that is
        # speech, not a listed name leaking into the transcript.
        self.assertEqual(result["listed_name_probes"], 0)
