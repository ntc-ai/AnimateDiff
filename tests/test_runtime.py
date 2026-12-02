"""Small offline checks for the supported motion and checkpoint paths."""

import unittest

import torch
from diffusers import AutoencoderKL, DDIMScheduler
from transformers import CLIPTextConfig, CLIPTextModel, CLIPTokenizer

from animatediff.models.unet import UNet3DConditionModel
from animatediff.pipelines.pipeline_animation import AnimationPipeline
from animatediff.utils.convert_from_ckpt import conv_attn_to_linear, convert_ldm_clip_checkpoint, renew_vae_attention_paths


class RuntimeTest(unittest.TestCase):
    def test_two_frame_diffusion(self):
        tokenizer = CLIPTokenizer(
            vocab={"<|startoftext|>": 0, "<|endoftext|>": 1, "a</w>": 2},
            merges=[],
            model_max_length=8,
        )
        text_encoder = CLIPTextModel(CLIPTextConfig(
            vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8,
        ))
        unet = UNet3DConditionModel(
            sample_size=8, block_out_channels=(32, 32),
            down_block_types=("CrossAttnDownBlock3D", "DownBlock3D"),
            up_block_types=("UpBlock3D", "CrossAttnUpBlock3D"),
            layers_per_block=1, cross_attention_dim=32, attention_head_dim=4,
            unet_use_cross_frame_attention=False, unet_use_temporal_attention=False,
            use_motion_module=True, motion_module_type="Vanilla",
            motion_module_kwargs=dict(
                num_attention_heads=4, num_transformer_block=1,
                attention_block_types=["Temporal_Self"], temporal_position_encoding=True,
            ),
        )
        vae = AutoencoderKL(
            block_out_channels=(32, 32), down_block_types=("DownEncoderBlock2D",) * 2,
            up_block_types=("UpDecoderBlock2D",) * 2, layers_per_block=1, sample_size=16,
        )
        pipe = AnimationPipeline(
            vae, text_encoder, tokenizer, unet,
            DDIMScheduler(num_train_timesteps=10, steps_offset=1, clip_sample=False),
        )
        pipe.set_progress_bar_config(disable=True)
        video = pipe("a", video_length=2, height=16, width=16, num_inference_steps=2,
                     guidance_scale=2.0, generator=torch.Generator().manual_seed(1)).videos
        self.assertEqual(tuple(video.shape), (1, 3, 2, 16, 16))
        self.assertTrue(torch.isfinite(video).all())

    def test_legacy_clip_checkpoint_uses_local_config(self):
        config = CLIPTextConfig(vocab_size=3, hidden_size=32, intermediate_size=64,
                                num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=8)
        original = CLIPTextModel(config)
        prefix = "cond_stage_model.transformer."
        checkpoint = {prefix+key: value for key, value in original.state_dict().items()}
        checkpoint[prefix+"text_model.embeddings.position_ids"] = torch.arange(8).unsqueeze(0)
        converted = convert_ldm_clip_checkpoint(checkpoint, config)
        for key, value in original.state_dict().items():
            torch.testing.assert_close(converted.state_dict()[key], value)

    def test_vae_checkpoint_projections(self):
        vae = AutoencoderKL(block_out_channels=(32,))
        for original, target in [("q", "to_q"), ("k", "to_k"), ("v", "to_v"), ("proj_out", "to_out.0")]:
            raw = "encoder.mid.attn_1." + original + ".weight"
            named = renew_vae_attention_paths([raw])[0]["new"]
            key = named.replace("encoder.mid.attn_1", "encoder.mid_block.attentions.0")
            self.assertEqual(key, "encoder.mid_block.attentions.0." + target + ".weight")
            value = torch.randn(32, 32, 1, 1)
            weights = {key: value}
            conv_attn_to_linear(weights)
            self.assertEqual(weights[key].shape, vae.state_dict()[key].shape)
            torch.testing.assert_close(weights[key], value[:, :, 0, 0])


if __name__ == "__main__":
    unittest.main()
