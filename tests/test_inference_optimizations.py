"""Exercise the sampler with real CPU attention and tiny weights."""

import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

import torch

from irodori_tts.config import ModelConfig
from irodori_tts.inference_runtime import (
    InferenceRuntime,
    RuntimeKey,
    SamplingRequest,
    find_flattening_point,
)
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import RFTimeCache, _trim_context_padding, sample_euler_rf_cfg


def tiny_config(**overrides):
    return ModelConfig(
        latent_dim=4,
        model_dim=16,
        num_heads=2,
        num_layers=1,
        text_vocab_size=32,
        text_dim=16,
        text_heads=2,
        text_layers=1,
        speaker_dim=16,
        speaker_heads=2,
        speaker_layers=1,
        use_speaker_condition=True,
        use_caption_condition=True,
        timestep_embed_dim=16,
        adaln_rank=4,
        **overrides,
    )


class InferenceOptimizationsTest(unittest.TestCase):
    def test_tail_index(self):
        for values, width, expected in [
            ([], 3, 0),
            ([1, 2], 0, 2),
            ([0, 0], 4, 0),
            ([1, 1, 0, 0], 2, 2),
            ([1, 1, 0], 5, 2),
            ([1, 2], 2, 2),
        ]:
            with self.subTest(values=values, width=width):
                latent = torch.tensor(values, dtype=torch.float32).reshape(-1, 1)
                self.assertEqual(find_flattening_point(latent, window_size=width), expected)

    def test_compact_mask_preserves_holes_and_later_batch_rows(self):
        state = torch.randn(2, 16, 4)
        mask = torch.zeros(2, 16, dtype=torch.bool)
        mask[0, 0] = mask[1, 6] = True
        compact_state, compact_mask = _trim_context_padding(state, mask)
        torch.testing.assert_close(compact_mask, mask[:, :8])
        torch.testing.assert_close(compact_state, state[:, :8])
        _, empty = _trim_context_padding(state, torch.zeros_like(mask))
        self.assertEqual(empty.shape, (2, 1))
        self.assertFalse(empty.any())

    @torch.inference_mode()
    def test_sampling_reuses_conditions_and_preserves_guidance(self):
        torch.manual_seed(7)
        cfg = tiny_config()
        model = TextToLatentRFDiT(cfg).eval()
        ids = torch.randint(32, (2, 16))
        text_mask = torch.arange(16)[None, :] < torch.tensor([[3], [7]])
        caption_mask = torch.arange(16)[None, :] < torch.tensor([[0], [2]])
        inputs = {
            "text_input_ids": ids,
            "text_mask": text_mask,
            "caption_input_ids": ids,
            "caption_mask": caption_mask,
            "ref_latent": torch.randn(2, 3, 4),
            "ref_mask": torch.ones(2, 3, dtype=torch.bool),
        }
        encoded = model.encode_conditions(**inputs)
        for mode in ("independent", "joint", "alternating"):
            options = dict(
                model=model,
                sequence_length=5,
                num_steps=4,
                seed=42,
                cfg_scale=2.0,
                cfg_guidance_mode=mode,
                t_schedule_mode="sway",
                speaker_kv_scale=1.5,
                speaker_kv_min_t=0.6,
                rescale_k=1.1,
                rescale_sigma=0.8,
                **inputs,
            )
            with self.subTest(mode=mode):
                expected = sample_euler_rf_cfg(**options)
                with patch.object(model, "encode_conditions", side_effect=AssertionError):
                    reused = sample_euler_rf_cfg(**options, encoded_conditions=encoded)
                    compact = sample_euler_rf_cfg(
                        **options, encoded_conditions=encoded, compact_context=True
                    )
                torch.testing.assert_close(reused, expected, rtol=0, atol=0)
                torch.testing.assert_close(compact, expected, rtol=1e-5, atol=1e-5)
                cache = RFTimeCache()
                cold = sample_euler_rf_cfg(**options, time_cache=cache)
                self.assertGreater(cache.size_bytes, 0)
                with patch.object(
                    model, "rf_time_modulations", side_effect=AssertionError("cache miss")
                ):
                    warm = sample_euler_rf_cfg(**options, time_cache=cache)
                    tiny_cache = RFTimeCache(max_bytes=1)
                    skipped = sample_euler_rf_cfg(**options, time_cache=tiny_cache)
                for actual in (cold, warm, skipped):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                self.assertEqual(tiny_cache.size_bytes, 0)

    @torch.inference_mode()
    def test_time_cache_keys_include_batch_shape_and_actual_time(self):
        model = TextToLatentRFDiT(tiny_config()).eval()
        one_row = 6 * model.cfg.model_dim * 4
        cache = RFTimeCache(max_bytes=2 * one_row)
        first = cache.get(model, 1.0, torch.ones(1))
        self.assertIs(cache.get(model, 1.0, torch.ones(1)), first)
        cache.get(model, 0.75, torch.full((1,), 0.75))
        pair = cache.get(model, 1.0, torch.ones(2))
        self.assertEqual(pair[0][0][0].shape, (2, 1, model.cfg.model_dim))
        self.assertEqual((len(cache.entries), cache.size_bytes), (1, 2 * one_row))

    @torch.inference_mode()
    def test_duration_condition_reuse_with_multiple_lengths_and_manual_seconds(self):
        cfg = tiny_config(
            use_duration_predictor=True,
            duration_architecture="pooled",
            duration_hidden_dim=16,
            duration_layers=1,
            duration_attention_heads=2,
        )
        model = TextToLatentRFDiT(cfg).eval()

        def tokenize(texts, max_length):
            ids = torch.zeros(len(texts), max_length, dtype=torch.long)
            mask = torch.zeros_like(ids, dtype=torch.bool)
            for row, text in enumerate(texts):
                n = min(max_length, len(text))
                ids[row, :n] = torch.arange(1, n + 1)
                mask[row, :n] = True
            return ids, mask

        tokenizer = SimpleNamespace(batch_encode=tokenize)
        runtime = InferenceRuntime(
            key=RuntimeKey("unused", "cpu", watermark=False),
            model_cfg=cfg,
            model=model,
            train_cfg=None,
            tokenizer=tokenizer,
            caption_tokenizer=tokenizer,
            codec=SimpleNamespace(sample_rate=100, model=SimpleNamespace(hop_length=4)),
            default_text_max_len=12,
            default_caption_max_len=8,
        )
        req = SamplingRequest(
            "今日", no_ref=True, caption="普通", seed=7, num_steps=3, min_seconds=0.2, max_seconds=1
        )
        other = replace(req, text="天気が良いですね", caption="元気", seed=42)

        def latents(plan, z, **kwargs):
            return z[:, : plan.patched_steps]

        with patch.object(runtime, "_finish_request", side_effect=latents):
            for b, expected_calls in [(other, 2), (replace(other, seconds=0.4), 2)]:
                with patch.object(
                    model, "encode_conditions", wraps=model.encode_conditions
                ) as encode:
                    combined = runtime.synthesize_batch([req, b])
                    self.assertEqual(encode.call_count, expected_calls)
                    self.assertEqual(
                        encode.call_args.kwargs["text_input_ids"].shape[0],
                        1 if b.seconds is None else 2,
                    )
                for got, request in zip(combined, (req, b), strict=True):
                    single = runtime.synthesize(request)
                    torch.testing.assert_close(got, single, rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    unittest.main()
