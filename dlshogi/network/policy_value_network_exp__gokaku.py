"""Gokaku-inspired transformer with dlshogi's features and policy/value heads.

The trunk follows the structure visible in the Gokaku v2.4 exported model:
two gated depthwise-convolution MLPs around a gated 2D-RoPE attention layer.
This is an independently implemented adaptation, not a compatible checkpoint
or an exact reproduction of Gokaku's unpublished training implementation.
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from dlshogi.common import FEATURES1_NUM, FEATURES2_NUM, MAX_MOVE_LABEL_NUM


class RMSNorm(nn.Module):
    """Per-token RMS normalization with a zero-initialized residual scale."""

    def __init__(self, channels, eps=1e-6):
        super().__init__()
        self.gamma = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x):
        # Keep FP32 accumulation while using the fused CUDA implementation. The
        # legacy ONNX exporter does not support aten::rms_norm.
        if torch.onnx.is_in_onnx_export():
            inv_rms = torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + self.eps)
            return (x.float() * inv_rms * (1.0 + self.gamma.float())).to(x.dtype)
        return F.rms_norm(x.float(), self.gamma.shape, 1.0 + self.gamma.float(), self.eps).to(x.dtype)


class Rotary2D(nn.Module):
    """Learnable row/column frequencies, shared across the batch and tokens."""

    def __init__(self, heads, head_dim):
        super().__init__()
        if head_dim % 2:
            raise ValueError('2D rotary attention requires an even head dimension')
        pairs = head_dim // 2
        rates = torch.exp(-math.log(10000.0) * torch.arange(pairs, dtype=torch.float32) / max(pairs, 1))
        frequencies = torch.zeros(heads, pairs, 2)
        frequencies[:, 0::2, 0] = rates[0::2]
        frequencies[:, 1::2, 1] = rates[1::2]
        self.frequencies = nn.Parameter(frequencies)
        coords = torch.arange(9, dtype=torch.float32)
        row, column = torch.meshgrid(coords, coords, indexing='ij')
        self.register_buffer('position_row', row.reshape(1, 1, 81, 1), persistent=False)
        self.register_buffer('position_column', column.reshape(1, 1, 81, 1), persistent=False)

    def forward(self, q, k):
        angles = (self.position_column * self.frequencies[None, :, None, :, 0]
                  + self.position_row * self.frequencies[None, :, None, :, 1])
        cos = angles.cos().to(dtype=q.dtype)
        sin = angles.sin().to(dtype=q.dtype)

        def rotate(x):
            even, odd = x[..., 0::2], x[..., 1::2]
            return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)

        return rotate(q), rotate(k)


class DepthwiseGatedMLP(nn.Module):
    def __init__(self, channels, hidden):
        super().__init__()
        self.norm1 = RMSNorm(channels)
        self.value = nn.Linear(channels, hidden, bias=False)
        self.gate = nn.Linear(channels, hidden, bias=False)
        self.conv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.out = nn.Linear(hidden, channels, bias=False)
        self.norm2 = RMSNorm(channels)

    def forward(self, x):
        h = self.norm1(x)
        # One matrix multiplication, while retaining separate Muon parameters.
        value, gate = F.linear(h, torch.cat((self.value.weight, self.gate.weight))).chunk(2, dim=-1)
        h = F.silu(value) * gate
        h = h.transpose(1, 2).reshape(-1, self.conv.in_channels, 9, 9)
        h = self.conv(h).flatten(2).transpose(1, 2)
        return self.norm2(self.out(h))


class GatedAttention(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        if channels % (4 * heads):
            raise ValueError(f'channels must be divisible by {4 * heads} for 2D rotary attention')
        self.heads = heads
        self.inner = channels // 2
        self.head_dim = self.inner // heads
        self.norm = RMSNorm(channels)
        self.query = nn.Linear(channels, self.inner, bias=False)
        self.key = nn.Linear(channels, self.inner, bias=False)
        self.value = nn.Linear(channels, self.inner, bias=False)
        self.gate = nn.Linear(channels, self.inner, bias=False)
        self.out = nn.Linear(self.inner, channels, bias=False)
        self.encoding = Rotary2D(heads, self.head_dim)

    def _split_heads(self, x):
        return x.reshape(-1, 81, self.heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        h = self.norm(x)
        q, k, v, gate = F.linear(h, torch.cat((self.query.weight, self.key.weight,
                                               self.value.weight, self.gate.weight))).chunk(4, dim=-1)
        q, k = self.encoding(self._split_heads(q), self._split_heads(k))
        v = self._split_heads(v)
        if torch.onnx.is_in_onnx_export():
            weights = torch.softmax(torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
            out = torch.matmul(weights, v)
        else:
            out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(-1, 81, self.inner)
        return self.out(out * torch.sigmoid(gate))


class TransformerBlock(nn.Module):
    def __init__(self, channels, heads=8):
        super().__init__()
        hidden = channels * 3 // 4
        self.mlp1 = DepthwiseGatedMLP(channels, hidden)
        self.attn = GatedAttention(channels, heads)
        self.mlp2 = DepthwiseGatedMLP(channels, hidden)

    def forward(self, x):
        x = x + self.mlp1(x)
        x = x + self.attn(x)
        return x + self.mlp2(x)


class PolicyValueNetwork(nn.Module):
    def __init__(self, blocks, channels, activation=None, fcl=256):
        super().__init__()
        if activation is not None and not isinstance(activation, nn.ReLU):
            raise ValueError('exp__gokaku uses fixed SiLU/GELU activations; activation suffixes are unsupported')
        if blocks < 1 or channels < 32 or channels % 32:
            raise ValueError('blocks must be positive and channels must be a positive multiple of 32')
        if fcl < 2:
            raise ValueError('fcl must be at least 2')
        self.activation_checkpoint = False
        self.stem_board = nn.Conv2d(FEATURES1_NUM, channels, 3, padding=1, bias=False)
        self.stem_info = nn.Linear(FEATURES2_NUM, channels, bias=False)
        self.blocks = nn.ModuleList(TransformerBlock(channels) for _ in range(blocks))
        # The reference graph uses a non-affine head BN followed by an affine scale.
        self.head_norm = nn.BatchNorm2d(channels, affine=False)
        self.head_gamma = nn.Parameter(torch.zeros(channels))
        self.head_beta = nn.Parameter(torch.zeros(channels))
        policy_hidden = channels // 2
        value_hidden = fcl // 2
        self.policy_fc = nn.Linear(channels, policy_hidden)
        self.policy_out = nn.Linear(policy_hidden, MAX_MOVE_LABEL_NUM, bias=False)
        self.value_fc1 = nn.Linear(channels, value_hidden)
        self.value_fc2 = nn.Linear(value_hidden, value_hidden)
        self.value_out = nn.Linear(value_hidden, 1)

    def matrix_parameters(self):
        # Route hidden matrices to Muon; keep the stem and output heads on AdamW.
        return {name for name, param in self.named_parameters()
                if name.startswith('blocks.') and name.endswith('.weight') and param.ndim == 2}

    def no_weight_decay(self):
        return {name for name, _ in self.named_parameters()
                if name.endswith(('.bias', '.gamma', 'head_gamma', 'head_beta', '.frequencies'))}

    def compile_training_blocks(self, **kwargs):
        """Compile the repeated trunk without unrolling the entire network.

        Assigning the compiled callable to each block's forward keeps the model
        and optimizer state dictionaries unchanged. Inductor can reuse its
        compiled graph for the other blocks with the same shape.
        """
        for block in self.blocks:
            block.forward = torch.compile(block.forward, **kwargs)

    def forward(self, x1, x2):
        # All dlshogi features2 planes are constant across the 9x9 board.
        info = x2[:, :, 0, 0]
        x = self.stem_board(x1).flatten(2).transpose(1, 2) + self.stem_info(info).unsqueeze(1)
        for block in self.blocks:
            if self.activation_checkpoint and self.training and torch.is_grad_enabled():
                x = checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        if torch.onnx.is_in_onnx_export() and not self.training:
            # The legacy exporter cannot infer channels after a dynamic reshape.
            # Eval-mode non-affine BN is equivalent to this broadcast expression.
            x = (x - self.head_norm.running_mean) * torch.rsqrt(self.head_norm.running_var + self.head_norm.eps)
        else:
            x = self.head_norm(x.transpose(1, 2).reshape(-1, self.stem_board.out_channels, 9, 9))
            x = x.flatten(2).transpose(1, 2)
        x = F.gelu(x * (1.0 + self.head_gamma) + self.head_beta)
        policy = self.policy_out(F.gelu(self.policy_fc(x))).transpose(1, 2).flatten(1)
        value = F.gelu(self.value_fc1(x)).mean(dim=1)
        value = self.value_out(F.gelu(self.value_fc2(value)))
        return policy, value
