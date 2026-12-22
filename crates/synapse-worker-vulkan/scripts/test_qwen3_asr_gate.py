from concurrent.futures import ThreadPoolExecutor
import socket
import struct
import time
import unittest

import qwen3_asr_gate as gate


class AsrGateTests(unittest.TestCase):
    def test_named_smoke_subset_exists_in_public_corpus(self):
        cases = gate.expand(gate.read_json(gate.REFERENCE / "qwen3-asr-corpus.json"))["cases"]
        self.assertEqual(len(cases), 6560)
        self.assertEqual(len(set(gate.SMOKE)), 10)
        self.assertTrue(set(gate.SMOKE) <= {c["id"] for c in cases})
        self.assertTrue(all((gate.TRACES / (id + ".json")).is_file() for id in gate.SMOKE))

    def test_progress_count_includes_partial_prefill_and_every_sixteen_predictions(self):
        req = {"valid_mel_frames": 810, "span": {"start": 35, "len": 106},
               "prompt_ids": [0] * 142, "forced_ids": [0] * 31}
        self.assertEqual(gate.progress_count(req, prefill_chunk=32), (27, 36))
        self.assertEqual(gate.progress_count(req), (27, 32))

    def test_phases_show_how_a_word_piece_slows_down_with_more_keys(self):
        # 27 encoder frames, three prefill chunks, then a frame per 16 pieces
        # whose steps take 10 ms, later 20 ms and at last 30 ms.
        req = {"valid_mel_frames": 810, "span": {"start": 35, "len": 106},
               "prompt_ids": [0] * 142, "forced_ids": [0] * 111}
        marks = [0.1 * (i + 1) for i in range(27)] + [3.0, 3.5, 4.0]
        for ms in (12, 10, 10, 20, 20, 30, 30):
            marks.append(marks[-1] + 16 * ms / 1000)
        timing = gate.phases(req, marks, marks[-1] + 0.25)
        self.assertAlmostEqual(timing["encoder_s"], 2.7)
        self.assertAlmostEqual(timing["prefill_s"], 1.3)
        self.assertAlmostEqual(timing["decode_s"], 16 * 0.132 + 0.25)
        self.assertEqual((timing["prompt_positions"], timing["word_pieces"]), (142, 112))
        windows = timing["decode_windows"]
        self.assertEqual([w["keys"] for w in windows], [174, 206, 238])
        for window, ms in zip(windows, (10, 20, 30)):
            self.assertAlmostEqual(window["ms_per_word_piece"], ms)

        short = {**req, "forced_ids": []}
        self.assertEqual(gate.phases(short, marks[:30], 4.5)["decode_windows"], [])

    def test_observed_frames_require_progress_before_encoder_output(self):
        for late in (False, True):
            with self.subTest(late=late):
                client, fake_worker = socket.socketpair()
                with client, fake_worker, ThreadPoolExecutor(max_workers=1) as threads:
                    worker = gate.Worker(client, None, "diagnostic", False)
                    request = {"req_id": "fixture", "observe": True, "span": {"len": 1}, "forced_ids": []}
                    progress = {"type": "PROGRESS", "req_id": "fixture", "completed": 1, "phase": "inference"}
                    def respond():
                        for _ in range(2):
                            gate.receive(fake_worker, time.monotonic() + 2)
                        gate.send(fake_worker, progress)
                        gate.send(fake_worker, {"type": "ASR_ENCODER_OUTPUT", "req_id": "fixture", "audio_tokens": 1})
                        gate.send(fake_worker, bytes(2048 * 4))
                        if late:
                            gate.send(fake_worker, {**progress, "completed": 2})
                        else:
                            gate.send(fake_worker, {"type": "ASR_TOKENS", "req_id": "fixture", "count": 1, "observe": True})
                            gate.send(fake_worker, struct.pack("<IIf", 11, 11, 0.125))

                    reply = threads.submit(respond)
                    if late:
                        with self.assertRaisesRegex(ValueError, "invalid progress order"):
                            worker.run(request, b"", expected_progress=1)
                    else:
                        self.assertEqual(worker.run(request, b"", expected_progress=1)["ids"], [11])
                    reply.result(timeout=2)


if __name__ == "__main__":
    unittest.main()
