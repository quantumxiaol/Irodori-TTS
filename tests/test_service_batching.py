import threading
import unittest
from concurrent.futures import CancelledError, ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_server.batching import SynthesisBatcher
from irodori_server.engine import Generation, ModelManager, ServiceSettings
from irodori_server.openai_api import chat_stream
from irodori_tts.inference_runtime import SamplingRequest


class ServiceBatchingTest(unittest.TestCase):
    def test_oldest_compatible_requests_and_input_order(self):
        calls = []

        def synthesize(reqs):
            calls.append([r.text for r in reqs])
            return calls[-1]

        batcher = SynthesisBatcher(2, 0, synthesize)
        self.addCleanup(batcher.close)
        reqs = [
            SamplingRequest(name, num_steps=n) for name, n in zip("ABC", [24, 40, 24], strict=True)
        ]
        reqs.append(SamplingRequest("D", speaker_uncond_mode="noise"))
        self.assertEqual(batcher.run(reqs), list("ABCD"))
        self.assertEqual(calls, [["A", "C"], ["B"], ["D"]])
        batcher.close()
        self.assertFalse(batcher.worker.is_alive())
        with self.assertRaisesRegex(RuntimeError, "shut down"):
            batcher.run(reqs)

    def test_failure_isolated_across_concurrent_callers(self):
        both = threading.Barrier(2)
        calls = []

        def synthesize(reqs):
            calls.append([r.text for r in reqs])
            if len(reqs) > 1 or reqs[0].text == "bad":
                raise ValueError("bad input")
            return [reqs[0].text]

        batcher = SynthesisBatcher(2, 1000, synthesize)
        self.addCleanup(batcher.close)

        def submit(text):
            both.wait(timeout=3)
            return batcher.run([SamplingRequest(text)])

        with ThreadPoolExecutor(max_workers=2) as pool:
            good, bad = [pool.submit(submit, text) for text in ("good", "bad")]
            self.assertEqual(good.result(timeout=5), ["good"])
            with self.assertRaisesRegex(ValueError, "bad input"):
                bad.result(timeout=5)
        self.assertCountEqual(calls[0], ["good", "bad"])
        self.assertCountEqual(calls[1:], [["good"], ["bad"]])

    def test_disconnected_caller_does_not_run_or_cancel_its_batch_peer(self):
        calls = []

        def synthesize(reqs):
            calls.append([r.text for r in reqs])
            return calls[-1]

        batcher = SynthesisBatcher(2, 1000, synthesize)
        self.addCleanup(batcher.close)
        stop = threading.Event()
        stop.set()
        with ThreadPoolExecutor(max_workers=2) as pool:
            dropped = pool.submit(batcher.run, [SamplingRequest("gone")], cancel_event=stop)
            live = pool.submit(batcher.run, [SamplingRequest("live")])
            self.assertEqual(live.result(timeout=5), ["live"])
            with self.assertRaises(CancelledError):
                dropped.result(timeout=5)
        self.assertEqual(calls, [["live"]])

    def test_disconnected_stream_finishes_active_segment_and_releases_shutdown(self):
        encoding, release, drained, next_segment = (threading.Event() for _ in range(4))

        def audio(request):
            yield 48000, None
            next_segment.set()
            yield 48000, None

        def encode(*args):
            encoding.set()
            release.wait(timeout=5)
            return bytes(24000)

        controller = SimpleNamespace(begin_tts_request=lambda: True, end_tts_request=drained.set)
        with patch("irodori_server.openai_api.encode_audio", side_effect=encode):
            response = chat_stream(
                SimpleNamespace(iter_audio=audio), controller, Generation("台詞"), "v4-large"
            )
            self.assertTrue(encoding.wait(timeout=3))
            response.stop.set()
            release.set()
            self.assertTrue(drained.wait(timeout=3))
        self.assertFalse(next_segment.is_set())

    def test_long_form_batches_segments_and_stream_leaves_future_segments_unstarted(self):
        settings = ServiceSettings(
            Path("."),
            Path("model"),
            Path("codec"),
            "cpu",
            "float32",
            max_batch_size=2,
            batch_wait_ms=0,
            default_num_steps=24,
        )
        manager = ModelManager(settings)
        self.addCleanup(manager.close)
        calls, paths = [], []

        def synthesize_batch(reqs, *, log_fn):
            calls.append([(r.text, r.seed, r.num_steps) for r in reqs])
            for r in reqs:
                path = Path(r.ref_wav)
                paths.append(path)
                self.assertEqual(path.read_bytes(), b"voice")
                self.assertTrue(r.reference_content_hash)
            return [SimpleNamespace(sample_rate=48000, audio=torch.tensor([r.seed])) for r in reqs]

        manager.runtime = SimpleNamespace(
            synthesize_batch=synthesize_batch,
            default_text_max_len=24,
            tokenizer_lock=threading.Lock(),
            tokenizer=SimpleNamespace(encode=lambda t: torch.zeros(len(t))),
        )
        req = Generation("甲。乙。丙。", b"voice", seed=42, chunk_length=6, use_memory_cache="on")
        sr, audio = manager.infer(req)
        self.assertEqual(sr, 48000)
        self.assertEqual(calls, [[("甲。", 42, 24), ("乙。", 43, 24)], [("丙。", 44, 24)]])
        self.assertEqual(audio.tolist(), [42, 43, 44])
        self.assertFalse(paths[-1].exists())
        calls.clear()
        req.num_steps = 32
        stream = manager.iter_audio(req)
        self.assertEqual(next(stream)[1].tolist(), [42])
        self.assertEqual(calls, [[("甲。", 42, 32)]])
        self.assertTrue(paths[-1].exists())
        stream.close()
        self.assertFalse(paths[-1].exists())
