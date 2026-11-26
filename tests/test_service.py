"""Wire-contract checks without downloading weights or requiring Metal."""

import base64
import hashlib
import io
import json
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from fastapi.testclient import TestClient

from irodori_server.engine import InvalidInputError, ServiceSettings, fit_token_limit, split_text
from irodori_server.service import create_app


class FakeManager:
    device, dtype, loaded = "cpu", "float32", True

    def infer(self, request):
        self.request = request
        return 48000, np.full(480, 0.2, dtype=np.float32)

    def iter_audio(self, request):
        yield self.infer(request)


class ServiceContractTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        settings = ServiceSettings(
            root, root / "model", root / "codec", "cpu", "float32", openai_api_key="test-key"
        )
        self.manager = FakeManager()
        self.client = TestClient(
            create_app(settings, self.manager, shutdown_callback=lambda: None),
            client=("127.0.0.1", 4096),
        )
        self.addCleanup(self.client.close)
        self.headers = {"api-key": "test-key"}
        buf = io.BytesIO()
        sf.write(buf, np.ones(480) * 0.2, 48000, format="WAV")
        self.wav = buf.getvalue()

    def test_model_and_speech(self):
        self.assertEqual(self.client.get("/v1/models").status_code, 401)
        self.assertEqual(self.client.get("/fishspeech/health").status_code, 401)
        header = {"Authorization": "Bearer test-key"}
        models = self.client.get("/v1/models", headers=header).json()["data"]
        self.assertEqual([m["id"] for m in models], ["v4-large"])
        params = {
            "model": "v4-large",
            "voice": "default",
            "input": "こんにちは。",
            "response_format": "wav",
            "instructions": "明るい声",
            "fish_speech": {"temperature": 0.9, "seed": 42},
        }
        res = self.client.post("/v1/audio/speech", headers=header, json=params)
        self.assertEqual(res.status_code, 200, res.text[:80] if res.is_error else "")
        self.assertEqual(sf.info(io.BytesIO(res.content)).samplerate, 48000)
        self.assertEqual(self.manager.request.caption, "明るい声")
        self.assertEqual(self.manager.request.seed, 42)
        self.assertIsNone(self.manager.request.num_steps)
        self.assertIsNone(self.manager.request.reference)
        params["model"] = "s2-pro"
        res = self.client.post("/v1/audio/speech", headers=header, json=params)
        self.assertEqual(res.json()["error"]["code"], "model_not_found")

    def test_irodori_sampling_steps_are_optional_strict_and_separate_from_fish_options(self):
        body = {
            "model": "v4-large",
            "voice": "default",
            "input": "テスト",
            "response_format": "wav",
            "fish_speech": {"seed": 42},
            "irodori": {"num_steps": 24},
        }
        res = self.client.post("/v1/audio/speech", headers=self.headers, json=body)
        self.assertEqual(res.status_code, 200)
        self.assertEqual((self.manager.request.seed, self.manager.request.num_steps), (42, 24))
        for invalid in (0, -1, True, "24", 1.5):
            body["irodori"]["num_steps"] = invalid
            res = self.client.post("/v1/audio/speech", headers=self.headers, json=body)
            self.assertEqual(res.status_code, 400)
            self.assertEqual(res.json()["error"]["param"], "irodori.num_steps")

    def test_chat_stream_with_inline_reference(self):
        params = {
            "model": "v4-large",
            "messages": [{"role": "assistant", "content": "テスト"}],
            "audio": {"voice": base64.b64encode(self.wav).decode(), "format": "pcm16"},
            "fish_speech": {"reference_text": "参考"},
            "stream": True,
            "irodori": {"num_steps": 32},
        }
        res = self.client.post("/v1/chat/completions", headers=self.headers, json=params)
        events = [line[6:] for line in res.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(events.pop(), "[DONE]")
        choices = [json.loads(e)["choices"][0] for e in events]
        self.assertEqual(choices[-1]["finish_reason"], "stop")
        pcm = b"".join(
            base64.b64decode(c["delta"]["audio"]["data"]) for c in choices if "audio" in c["delta"]
        )
        self.assertEqual(len(pcm), 480)
        self.assertEqual(self.manager.request.reference, self.wav)
        self.assertEqual(self.manager.request.num_steps, 32)

    def test_batch_download_and_shutdown(self):
        files = {
            "ref_audio": ("ref.wav", self.wav),
            "text_file": ("lines.txt", "一。\n\n二。".encode()),
        }
        res = self.client.post(
            "/fishspeech/tts/voice_clone_batch_file",
            headers=self.headers,
            files=files,
            data={"ref_text": "参考", "output_prefix": "ab", "num_steps": 24},
        )
        self.assertEqual(res.status_code, 200)
        self.assertEqual(self.manager.request.num_steps, 24)
        self.assertEqual(
            self.manager.request.reference_content_hash, hashlib.sha256(self.wav).hexdigest()
        )
        audios = res.json()["audio_paths"]
        self.assertEqual([a["filename"] for a in audios], ["ab_1.wav", "ab_3.wav"])
        for item in audios:
            self.assertEqual(
                self.client.get(item["url"], headers=self.headers).content[:4], b"RIFF"
            )
        self.assertEqual(
            self.client.post("/fishspeech/admin/shutdown", headers=self.headers).status_code, 403
        )
        self.assertEqual(
            self.client.post(
                "/fishspeech/admin/shutdown",
                headers={**self.headers, "X-Fish-Speech-Admin": "shutdown"},
            ).status_code,
            202,
        )

    def test_named_voice_and_cache_settings(self):
        root = self.client.app.state.settings.storage_root / "voices" / "my-voice"
        root.mkdir(parents=True)
        (root / "ref.wav").write_bytes(self.wav)
        (root / "ref.lab").write_text("参考", encoding="utf-8")
        result = self.client.post(
            "/v1/audio/speech",
            headers=self.headers,
            json={
                "model": "v4-large",
                "voice": {"id": "my-voice"},
                "input": "テスト",
                "response_format": "pcm",
                "fish_speech": {"use_memory_cache": "on"},
            },
        )
        self.assertEqual(result.status_code, 200)
        self.assertEqual(self.manager.request.reference, self.wav)
        self.assertEqual(self.manager.request.use_memory_cache, "on")

    def test_health_reports_the_configured_cuda_device_in_gib(self):
        self.manager.device = "cuda:1"
        gib = 1024**3
        with ExitStack() as stack:
            stack.enter_context(patch("torch.cuda.is_available", return_value=True))
            counters = {
                "memory_allocated": 1,
                "memory_reserved": 2,
                "max_memory_allocated": 3,
                "max_memory_reserved": 4,
            }
            for attr, size in counters.items():
                stack.enter_context(patch(f"torch.cuda.{attr}", return_value=size * gib))
            get_info = stack.enter_context(
                patch("torch.cuda.mem_get_info", return_value=(2 * gib, 6 * gib))
            )
            response = self.client.get("/fishspeech/health", headers=self.headers)
        self.assertEqual(response.status_code, 200)
        get_info.assert_called_once_with("cuda:1")
        health = response.json()
        self.assertEqual(
            [
                health["cuda_" + field + "_gib"]
                for field in (
                    "allocated",
                    "reserved",
                    "peak_allocated",
                    "peak_reserved",
                    "free",
                    "total",
                )
            ],
            [1, 2, 3, 4, 2, 6],
        )

    def test_batch_file_error_keeps_original_line_number(self):
        self.client.app.state.settings.max_batch_size = 2

        def infer(request):
            if request.text == "二。":
                raise ValueError("invalid audio")
            return 48000, np.ones(240, dtype=np.float32)

        with patch.object(self.manager, "infer", side_effect=infer):
            res = self.client.post(
                "/fishspeech/tts/voice_clone_batch_file",
                headers=self.headers,
                files={
                    "ref_audio": ("ref.wav", self.wav),
                    "text_file": ("lines.txt", "一。\n\n二。".encode()),
                },
                data={"ref_text": "参考"},
            )
        self.assertEqual(res.status_code, 422)
        self.assertEqual(res.json()["detail"], "Line 3: invalid audio")

    def test_token_limit_preserves_tail(self):
        class Tokenizer:
            def encode(self, text):
                return torch.zeros(len(text) + 1)

        text = "テストです。" * 25
        result = list(fit_token_limit(text, Tokenizer(), 10, split=True))
        self.assertEqual("".join(result), text)
        self.assertTrue(all(len(segment) + 1 <= 10 for segment in result))
        with self.assertRaises(InvalidInputError):
            list(fit_token_limit(text, Tokenizer(), 10, split=False))

    def test_japanese_chunk_boundaries(self):
        sentence = "おはよう。今日は晴れです。" * 40
        segments = list(split_text(sentence, 100))
        self.assertEqual("".join(segments), sentence)
        self.assertTrue(all(len(s.encode()) <= 100 for s in segments))
