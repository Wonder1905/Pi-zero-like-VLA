#!/usr/bin/env python3
"""
VLA test: Text + State + Vision + Actions
AR mode (discrete) | FM mode (continuous)
Usage: python test_vla_standalone.py --mode both
"""

import torch

from configuration_qwen2_5_vla import Qwen2_5_VLAConfig, Qwen2_5_VLVisionConfig
from modeling_qwen2_5_vla import Qwen2_5_VLAForConditionalGeneration


def make_random_visual_inputs( batch_size=1, images_per_sample=1, device='cpu'):
    t_grid, h_grid, w_grid = 1, 16, 16
    dpixel = 1176
    tokens_per_image = 64
    patches_per_image = 256

    num_images_total = batch_size * images_per_sample
    total_patches = patches_per_image * num_images_total

    image_grid_thw = torch.tensor([[t_grid, h_grid, w_grid]] * num_images_total, dtype=torch.long, device=device)
    pixel_values = torch.randn(total_patches, dpixel, device=device)
    image_tokens_per_sample = [tokens_per_image * images_per_sample] * batch_size

    return pixel_values, image_grid_thw, image_tokens_per_sample



def create_test_config(autoregressive=True, small_model=True):
    # for debugging use small_model
    if small_model:
        config = Qwen2_5_VLAConfig(
            vocab_size=152064, hidden_size=256, intermediate_size=1024,
            num_hidden_layers=4, num_attention_heads=8, num_key_value_heads=2,
            max_position_embeddings=2048, rms_norm_eps=1e-05, use_cache=True,
            tie_word_embeddings=False, rope_theta=1000000.0, attention_dropout=0.0,
            autoregressive=autoregressive, action_vocab_size=1026, dim_action_input=26,
            hidden_size_action=128, intermediate_size_action=512, dim_joint_state=88,
            action_chunk_size=30, action_expert=True, continuous_states=True,
            action_start_token_id=151657, action_token_id=151658, state_token_id=151659,
            mtp_heads=3, no_text_loss=(not autoregressive), combine_images_after_visual=False,
            rope_scaling={"type": "default", "rope_type": "default", "mrope_section": [5, 5, 6]},
            vision_config={"depth": 2, "hidden_size": 1024, "intermediate_size": 2816,
                          "num_heads": 16, "in_channels": 3, "patch_size": 14,
                          "spatial_merge_size": 2, "temporal_patch_size": 2,
                          "window_size": 28, "out_hidden_size": 256, "fullatt_block_indexes": [1]},
            image_token_id=151655, video_token_id=151656, vision_start_token_id=151652
        )
    else:
        config = Qwen2_5_VLAConfig(autoregressive=autoregressive)
    
    return config


def create_test_inputs_ar(config, pixel_values, image_grid_thw, image_tokens_per_sample, batch_size=1, seq_len=20, device='cpu'):
    """AR inputs: text + [vision_start + image tokens] + text + state + discrete action tokens.

    image_tokens_per_sample: list[int] with length batch_size
    """
    action_chunk_size = 30
    # 5 is a random number I chose
    IMAGE_START_TOKEN_ID = 5
    # Create input_ids with proper image tokens
    # image_tokens_per_sample is a list with one value per batch element
    if isinstance(image_tokens_per_sample, list):
        num_image_tokens = image_tokens_per_sample[0]
    else:
        num_image_tokens = image_tokens_per_sample
    
    # Make input_ids: text + image tokens + text + state + action tokens 
    seq_length = seq_len + num_image_tokens + 1 + action_chunk_size  # +1 for state token
    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_length), device=device)
    
    input_ids[:, IMAGE_START_TOKEN_ID:IMAGE_START_TOKEN_ID+num_image_tokens] = config.image_token_id
    
    # Insert state token before actions
    state_pos = seq_length - action_chunk_size - 1
    input_ids[:, state_pos] = config.state_token_id
    
    action_start_pos = seq_length - action_chunk_size
    input_ids[:, action_start_pos:action_start_pos+action_chunk_size] = config.action_token_id

    # Create action_input_ids (discrete action token IDs for AR mode)
    action_input_ids = torch.randint(0, config.action_vocab_size, (batch_size, action_chunk_size), device=device)
    
    # Create labels: clone input_ids and replace action positions with actual action IDs
    labels = input_ids.clone()
    labels[:, :action_start_pos] = -100  # Mask out all non-action tokens
    labels[:, action_start_pos:action_start_pos+action_chunk_size] = action_input_ids
    
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    
    # Create action_mask: True for action token positions, False otherwise
    action_mask = torch.zeros_like(input_ids, dtype=torch.bool, device=device)
    action_mask[:, action_start_pos:action_start_pos+action_chunk_size] = True

    return {
        'input_ids': input_ids,
        'action_input_ids': action_input_ids,
        'state_embeds': torch.randn(batch_size, config.dim_joint_state, device=device),
        'attention_mask': attention_mask,
        'action_mask': action_mask,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'labels': labels,
    }


def create_test_inputs_fm(config, pixel_values, image_grid_thw, image_tokens_per_sample, batch_size=1, seq_len=20, device='cpu'):
    """FM inputs: text + [vision_start + image tokens] + text + state + continuous action vectors."""
    action_chunk_size = 30
    # 5 is a random number I chose
    IMAGE_START_TOKEN_ID = 5
    # Create input_ids with proper image tokens
    if isinstance(image_tokens_per_sample, list):
        num_image_tokens = image_tokens_per_sample[0]
    else:
        num_image_tokens = image_tokens_per_sample
    
    # Make input_ids: text + image tokens + text + state + action tokens (actions at END)
    seq_length = seq_len + num_image_tokens + 1 + action_chunk_size  # +1 for state token
    input_ids = torch.randint(1, config.vocab_size, (batch_size, seq_length), device=device)
    
    # Insert image tokens at positions 5 onwards
    input_ids[:, IMAGE_START_TOKEN_ID:IMAGE_START_TOKEN_ID+num_image_tokens] = config.image_token_id
    
    # Insert state token before actions
    state_pos = seq_length - action_chunk_size - 1
    input_ids[:, state_pos] = config.state_token_id
    
    # Insert action tokens at the END of sequence (no trailing state tokens)
    action_start_pos = seq_length - action_chunk_size
    input_ids[:, action_start_pos:action_start_pos+action_chunk_size] = config.action_token_id

    actions_continuous = torch.rand((batch_size, action_chunk_size, config.dim_action_input), device=device)

    labels = actions_continuous.clone()
    attention_mask = torch.ones_like(input_ids, dtype=torch.long, device=device)
    
    # Create action_mask: True for action token positions, False otherwise
    action_mask = torch.zeros_like(input_ids, dtype=torch.bool, device=device)
    action_mask[:, action_start_pos:action_start_pos+action_chunk_size] = True

    return {
        'input_ids': input_ids,
        'action_input_ids': None,
        'actions_continuous': actions_continuous,
        'state_embeds': torch.randn(batch_size, config.dim_joint_state, device=device),
        'attention_mask': attention_mask,
        'action_mask': action_mask,
        'pixel_values': pixel_values,
        'image_grid_thw': image_grid_thw,
        'labels': labels,
    }


def test_ar_mode(device='cpu'):
    """Test AR mode: Text + State + Vision + Discrete Actions"""
    config = create_test_config(autoregressive=True, small_model=True)
    model = Qwen2_5_VLAForConditionalGeneration(config).to(device)
    batch_size = 1 
    # Random visual inputs
    pixel_values, image_grid_thw, image_tokens_per_sample = make_random_visual_inputs( batch_size=batch_size, images_per_sample=1, device=device)
    inputs = create_test_inputs_ar(
        config,
        pixel_values, image_grid_thw, image_tokens_per_sample,
        batch_size=batch_size,
        seq_len=30,
        device=device,
    )
    
    # Forward + backward
    outputs = model(**inputs)
    outputs.loss.backward()
    return True



def test_fm_mode(device='cpu'):
    """Test FM mode: Text + State + Vision + Continuous Actions"""
    config = create_test_config(autoregressive=False, small_model=True)
    model = Qwen2_5_VLAForConditionalGeneration(config).to(device)
    batch_size = 1 
    # Random visual inputs
    pixel_values, image_grid_thw, image_tokens_per_sample, = make_random_visual_inputs( batch_size=batch_size, images_per_sample=1, device=device)
    inputs = create_test_inputs_fm(
        config,
        pixel_values, image_grid_thw, image_tokens_per_sample,
        batch_size=batch_size,
        seq_len=30,
        device=device,
    )
    
    # Forward + backward
    outputs = model(**inputs)
    outputs.loss.backward()
    return True




def main():
    device = 'cpu'
    
    test_ar_mode(device=device)

    test_fm_mode(device=device)

    print("✓ Tests passed\n")


if __name__ == "__main__":
    main()
