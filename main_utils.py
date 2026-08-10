# Derived from https://github.com/MichalGeyer/pnp-diffusers/blob/main/pnp_utils.py
# Derived from https://github.com/huggingface/diffusers
import os
import random
import numpy as np

import torch
from torchvision import transforms as T

import xformers


@torch.no_grad()
def seed_everything(seed):
    """Seed all random number generators."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

@torch.no_grad()
def register_time(unet, t):
    """Register the current diffusion timestep in UNet attention layers."""
    up_res_dict = {1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
    for res in up_res_dict:
        for block in up_res_dict[res]:
            module = unet.up_blocks[res].attentions[block].transformer_blocks[0].attn1
            setattr(module, "t", t)
            module = unet.up_blocks[res].attentions[block].transformer_blocks[0].attn2
            setattr(module, "t", t)

@torch.no_grad()
def attention_feature_capture(self, hidden_states, encoder_hidden_states=None, attention_mask=None, scale=1.0, temb=None):
        """Run attention and capture self-attention features during inversion."""
        is_cross = encoder_hidden_states is not None
        residual = hidden_states

        if self.spatial_norm is not None:
            hidden_states = self.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, key_tokens, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        attention_mask = self.prepare_attention_mask(attention_mask, key_tokens, batch_size)
        if attention_mask is not None:
            _, query_tokens, _ = hidden_states.shape
            attention_mask = attention_mask.expand(-1, query_tokens, -1)

        if self.group_norm is not None:
            hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = self.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif self.norm_cross:
            encoder_hidden_states = self.norm_encoder_hidden_states(encoder_hidden_states)

        key = self.to_k(encoder_hidden_states)
        value = self.to_v(encoder_hidden_states)

        query = self.head_to_batch_dim(query).contiguous()
        key = self.head_to_batch_dim(key).contiguous()
        value = self.head_to_batch_dim(value).contiguous()
        
        hidden_states = xformers.ops.memory_efficient_attention(
            query, key, value, attn_bias=attention_mask, op=self.processor.attention_op, scale=self.scale
        )
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = self.batch_to_head_dim(hidden_states)

        if (hasattr(self, "place_in_unet")) and (self.place_in_unet=="up"):
            if is_cross:
                pass
            else:
                key = (self.place_in_unet, self.attn_name_value, self.t, self.res, self.block)
                self.our_pipeline.attention_feature_buffer[key] = hidden_states.detach()

        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if self.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / self.rescale_output_factor

        return hidden_states

@torch.no_grad()
def register_attention_feature_capture(model, injection_schedule):
    """Replace UNet attention forward with capture mode."""
    with torch.no_grad():
        res_dict = {0: [], 1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
        for res in res_dict:
            for block in res_dict[res]:
                for attn_name in ["attn1", "attn2"]:
                    module = getattr(model.unet.up_blocks[res].attentions[block].transformer_blocks[0], attn_name)
                    module.forward = attention_feature_capture.__get__(module, type(module))
                    setattr(module, "our_pipeline", model)
                    setattr(module, "injection_schedule", injection_schedule)
                    setattr(module, "res", res)
                    setattr(module, "block", block)
                    setattr(module, "attn_name_value", attn_name)
                    setattr(module, "place_in_unet", "up")

@torch.no_grad()
def attention_feature_injection(self, hidden_states, encoder_hidden_states=None, attention_mask=None, scale=1.0, temb=None):
        """Run attention and inject stored self-attention features during sampling."""
        is_cross = encoder_hidden_states is not None
        residual = hidden_states

        if self.spatial_norm is not None:
            hidden_states = self.spatial_norm(hidden_states, temb)

        input_ndim = hidden_states.ndim

        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)

        batch_size, key_tokens, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )

        attention_mask = self.prepare_attention_mask(attention_mask, key_tokens, batch_size)
        if attention_mask is not None:
            _, query_tokens, _ = hidden_states.shape
            attention_mask = attention_mask.expand(-1, query_tokens, -1)

        if self.group_norm is not None:
            hidden_states = self.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)

        query = self.to_q(hidden_states)

        if encoder_hidden_states is None:
            encoder_hidden_states = hidden_states
        elif self.norm_cross:
            encoder_hidden_states = self.norm_encoder_hidden_states(encoder_hidden_states)

        key = self.to_k(encoder_hidden_states)
        value = self.to_v(encoder_hidden_states)

        query = self.head_to_batch_dim(query).contiguous()
        key = self.head_to_batch_dim(key).contiguous()
        value = self.head_to_batch_dim(value).contiguous()
        
        hidden_states = xformers.ops.memory_efficient_attention(
            query, key, value, attn_bias=attention_mask, op=self.processor.attention_op, scale=self.scale
        )
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = self.batch_to_head_dim(hidden_states)

        if (hasattr(self, "place_in_unet")) and (self.place_in_unet=="up"):
            if is_cross:
                pass
            else:
                key = (self.place_in_unet, self.attn_name_value, self.t, self.res, self.block)
                hidden_states_inject = self.our_pipeline.attention_feature_buffer.get(key, None)
                hidden_states[0] = hidden_states_inject


        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)

        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)

        if self.residual_connection:
            hidden_states = hidden_states + residual

        hidden_states = hidden_states / self.rescale_output_factor

        return hidden_states

@torch.no_grad()
def register_attention_feature_injection(model, injection_schedule):
    """Replace UNet attention forward with injection mode."""
    with torch.no_grad():
        res_dict = {0: [], 1: [0, 1, 2], 2: [0, 1, 2], 3: [0, 1, 2]}
        for res in res_dict:
            for block in res_dict[res]:
                for attn_name in ["attn1", "attn2"]:
                    module = getattr(model.unet.up_blocks[res].attentions[block].transformer_blocks[0], attn_name)
                    module.forward = attention_feature_injection.__get__(module, type(module))
                    setattr(module, "our_pipeline", model)
                    setattr(module, "injection_schedule", injection_schedule) 
                    setattr(module, "res", res)
                    setattr(module, "block", block)
                    setattr(module, "attn_name_value", attn_name)
                    setattr(module, "place_in_unet", "up")