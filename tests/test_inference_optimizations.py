"""Exercise the sampler with real CPU attention and tiny weights."""

import unittest
from unittest.mock import patch

import torch

from irodori_tts.config import ModelConfig
from irodori_tts.inference_runtime import find_flattening_point
from irodori_tts.model import TextToLatentRFDiT
from irodori_tts.rf import _trim_context_padding, sample_euler_rf_cfg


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
        cfg = ModelConfig(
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
        )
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


if __name__ == "__main__":
    unittest.main()
