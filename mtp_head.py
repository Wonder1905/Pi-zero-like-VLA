"""
Multi-Trajectory Prediction (MTP) Head for Qwen2.5-VLA

This module implements MTP which predicts multiple future action trajectories,
helping the model learn more robust action representations.

Adapted from qwen2_vla_ar implementation.
"""
import torch
import torch.nn as nn


class Qwen2RMSNorm(nn.Module):
    """RMS Normalization layer (same as in main modeling file)"""
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class MTPModule(nn.Module):
    """
    Single MTP prediction module that predicts one future trajectory.
    
    Each module:
    1. Takes previous and current action embeddings
    2. Upscales previous embeddings to match hidden_size
    3. Concatenates and projects them
    4. Processes through a decoder layer
    """
    def __init__(self, config, decoder_layer, idx_):
        super().__init__()
        # Project concatenated embeddings (2x hidden_size) to action hidden size
        self.linear_proj = nn.Linear(config.hidden_size * 2, config.hidden_size_action)
        
        # Upscale action embeddings from hidden_size_action to hidden_size
        self.upscale_prev = nn.Linear(config.hidden_size_action, config.hidden_size)
        
        # Normalization layers
        self.rms_norm_prev = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rms_norm_curr = Qwen2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # Decoder layer for processing (layer_idx starts after main model layers)
        self.decoder_layer = decoder_layer(config, config.num_hidden_layers + idx_)
    
    def forward(self, embed_states, hidden_states_prev, input_embeds, decoder_args) -> torch.Tensor:
        """
        Forward pass for single MTP module.
        
        Args:
            embed_states: State embeddings
            hidden_states_prev: Previous action embeddings (hidden_size_action)
            input_embeds: Current action embeddings (hidden_size)
            decoder_args: Arguments for decoder layer (attention_mask, position_ids, etc.)
            
        Returns:
            Output from decoder layer
        """
        # Upscale previous action embeddings to full hidden size
        hidden_states_prev = self.upscale_prev(hidden_states_prev)
        hidden_states_prev = self.rms_norm_prev(hidden_states_prev)
        
        # Normalize current embeddings
        hidden_states = self.rms_norm_curr(input_embeds)
        
        # Concatenate previous and current along hidden dimension
        hidden_states = torch.cat([hidden_states_prev, hidden_states], dim=-1)
        
        # Project back to action hidden size
        hidden_states = self.linear_proj(hidden_states)
        
        # Process through decoder layer
        hidden_states = self.decoder_layer(embed_states, hidden_states, **decoder_args)
        
        return hidden_states


class MTPHead(nn.Module):
    """
    Multi-Trajectory Prediction Head.
    
    Consists of multiple MTPModules, each predicting a different future trajectory.
    This helps the model learn richer action representations by considering multiple
    possible futures.
    
    Args:
        config: Model configuration with mtp_heads parameter
        decoder_layer: Decoder layer class to use for each MTP module
    """
    def __init__(self, config, decoder_layer):
        super().__init__()
        self.num_modules = config.mtp_heads
        
        # Create multiple MTP modules, one for each trajectory prediction
        self.mtp_modules = nn.ModuleList([
            MTPModule(config, decoder_layer, idx_) 
            for idx_ in range(self.num_modules)
        ])
    
    def forward(self, embed_states, hidden_states, input_action_tokens, decoder_args) -> torch.Tensor:
        """
        Forward pass for MTP head.
        
        Args:
            embed_states: State embeddings from main model
            hidden_states: Current action hidden states (from last layer)
            input_action_tokens: Initial action token embeddings
            decoder_args: Dictionary with decoder arguments (attention_mask, position_ids, etc.)
            
        Returns:
            List of action embeddings, one from each MTP module
        """
        mtp_embeds = []
        
        for mtp_module in self.mtp_modules:
            # Each module predicts next trajectory step
            hidden_states = mtp_module(
                embed_states, 
                hidden_states, 
                input_action_tokens, 
                decoder_args
            )
            # Extract action output (second element of tuple)
            mtp_embeds.append(hidden_states[0][1])
        
        return mtp_embeds
