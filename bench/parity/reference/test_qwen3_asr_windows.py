import io
import json
from pathlib import Path
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from prepare_qwen3_asr_windows import NEW_FLEURS, fleurs_rows, old_cases
from qwen3_asr_mask_fix import install
from run_qwen3_asr_windows import HERE, incomplete


class WindowedReferenceTest(unittest.TestCase):
    def test_literal_quotes_do_not_join_fleurs_transcript_rows(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "test.tsv").write_text('2\tb.wav\t"Hello\thello\tX\t100\tmale\n'
                                          '1\ta.wav\tGoodbye\tgoodbye\tX\t100\tfemale\n')
            with tarfile.open(root / "test.tar.gz", "w:gz") as archive:
                for name in ("a.wav", "b.wav"):
                    member = tarfile.TarInfo(f"test/{name}")
                    member.size = 1
                    archive.addfile(member, io.BytesIO(b"a"))
            sources = {f"data/en_us/{key}": {"url": root / filename, "sha256": "test"}
                       for key, filename in (("test.tsv", "test.tsv"), ("audio/test.tar.gz", "test.tar.gz"))}
            with patch("prepare_qwen3_asr_windows.fetch", side_effect=lambda url, *_: url), patch(
                "prepare_qwen3_asr_windows.audio_member",
                return_value={"sample_count": 100, "sample_rate": 16000, "channels": 1},
            ):
                _, rows = fleurs_rows("en", "en_us", sources, root, lambda rows: rows)
        self.assertEqual([row["ground_truth"] for row in rows], ["Goodbye", '"Hello'])

    def test_population_excludes_unserved_languages_and_copies_only_one_window(self):
        original = json.loads((HERE / "qwen3-asr-corpus.json").read_bytes())
        copied, rebuilt, refusal = old_cases(original)
        self.assertEqual(len(copied), 71)
        self.assertEqual(len(rebuilt), 82)
        self.assertEqual(len(NEW_FLEURS), 14)
        self.assertEqual(refusal["id"], "over-limit")
        self.assertTrue(all(c["sample_count"] // 160 <= 800 for c in copied))
        self.assertFalse(any(c["split"] == "fleurs-el-test" for c in copied + rebuilt))
        self.assertTrue(all(len(c["terms"]) in (0, 30) for c in rebuilt))

    def test_mask_is_shared_by_layers_but_only_for_multiple_windows(self):
        hooks = []
        layers = [SimpleNamespace(register_forward_pre_hook=lambda hook, **_: hooks.append(hook))
                  for _ in range(2)]

        class Mask:
            dtype = "float32"

            def __getitem__(self, indices):
                self.indices = indices
                return -100

        mask = Mask()
        builds = []

        def make_mask(hidden_states, sizes):
            builds.append((hidden_states, sizes))
            return mask

        def forward(boundaries):
            class Sizes(list):
                def numel(self):
                    return len(self)

            return [hook(layer, ("hidden", Sizes(boundaries)), {})[1].get("attention_mask")
                    for hook, layer in zip(hooks, layers)]

        tower = SimpleNamespace(config=SimpleNamespace(_attn_implementation="sdpa"), layers=layers,
                                forward=forward, _prepare_attention_mask=make_mask)
        with patch.dict(sys.modules, torch=SimpleNamespace(finfo=lambda _: SimpleNamespace(min=-100))):
            install(tower)
            self.assertEqual(tower.forward([0, 104]), [None, None])
            self.assertEqual(builds, [])
            self.assertEqual(tower.forward([0, 104, 105]), [mask, mask])
            self.assertEqual(mask.indices, (0, 0, 103, 104))
            self.assertEqual(tower.forward([0, 104, 112]), [mask, mask])
            self.assertEqual(builds, [("hidden", [0, 104, 105]), ("hidden", [0, 104, 112])])

    def test_resume_selects_only_missing_cases_longest_first(self):
        cases = [{"id": "short", "sample_count": 101}, {"id": "done", "sample_count": 500},
                 {"id": "long", "sample_count": 1000}]

        def inspect(_result, _run_sha, case, *_args):
            if case["id"] != "done":
                raise FileNotFoundError(case["id"])
            return {}

        with TemporaryDirectory() as folder, patch("run_qwen3_asr_windows.inspect_case", inspect):
            result = Path(folder)
            (result / "q8").mkdir()
            (result / "q8" / "done.json").write_text("{}")
            with patch("run_qwen3_asr_windows.check_q8"):
                missing, pending = incomplete(result, "venue", cases, set())
        self.assertEqual(missing, ["FP32 long: long", "FP32 short: short"])
        self.assertEqual([case["id"] for case, _ in pending["fp32"]], ["long", "short"])
        self.assertEqual(pending["q8"], [])


if __name__ == "__main__":
    unittest.main()
