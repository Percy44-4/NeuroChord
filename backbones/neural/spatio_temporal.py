import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...config import NeuralEncoderConfig
from ...layers.common.norm import accumulation_dtype, functional_layer_norm
from ...layers.common.validation import floating_tensor, positive_ints


class TemporalMultiScaleStem(nn.Module):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__()
        kernels = config.temporal_kernel_sizes
        self.kernel_sizes = kernels
        self.stride = config.temporal_stride
        self.sample_rate_hz = config.sample_rate_hz
        self.num_timepoints = config.num_timepoints
        width = config.conv_channels
        branch_width = max(1, math.ceil(width / len(kernels)))
        self.branches = nn.ModuleList(
            nn.Conv2d(1, branch_width, (1, k), stride=(1, config.temporal_stride), padding=(0, k // 2))
            for k in kernels
        )
        self.fuse = nn.Conv2d(len(kernels) * branch_width, width, 1)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, signal: Tensor) -> Tensor:
        x = signal.unsqueeze(1)
        scales = [F.gelu(branch(x)) for branch in self.branches]
        return self.dropout(F.gelu(self.fuse(torch.cat(scales, dim=1))))

    def convolution_windows(self, *, seconds: bool = True, include_refinement: bool = False) -> Tensor:
        centers = torch.arange(0, self.num_timepoints, self.stride, device=self.fuse.weight.device)
        radii = centers.new_tensor(self.kernel_sizes)[:, None] // 2
        first = (centers - self.stride).clamp_min(0) if include_refinement else centers
        last = (centers + self.stride).clamp_max(centers[-1]) if include_refinement else centers
        start = (first - radii).clamp_min(0)
        stop = (last + radii + 1).clamp_max(self.num_timepoints)
        bounds = torch.stack((start, stop), dim=-1)
        return bounds.float() / self.sample_rate_hz if seconds else bounds


class ChannelSqueezeExcitation(nn.Module):
    def __init__(self, num_channels: int, reduction: int):
        super().__init__()
        positive_ints(num_channels=num_channels, reduction=reduction)
        hidden = max(1, num_channels // reduction)
        self.reduce = nn.Linear(num_channels, hidden)
        self.expand = nn.Linear(hidden, num_channels)

    def forward(self, features: Tensor) -> Tensor:
        floating_tensor(features, 'sensor feature maps', (None, None, self.reduce.in_features, None))
        sensor_summary = features.mean(dim=(1, 3), dtype=accumulation_dtype(features)).to(self.reduce.weight.dtype)
        gates = self.expand(F.gelu(self.reduce(sensor_summary))).sigmoid()
        return features * gates[:, None, :, None]


class SpatialProjectionStage(nn.Module):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__()
        channels, width = config.conv_channels, config.embed_dim
        self.spatial = nn.Conv2d(channels, channels, (config.num_channels, 1), groups=channels)
        self.project = nn.Conv1d(channels, width, 1)
        self.temporal = nn.Conv1d(width, width, 3, padding=1, groups=width)
        self.dropout = nn.Dropout(config.dropout)
        self.norm = nn.LayerNorm(width, eps=config.norm_eps)

        length = (config.num_timepoints - 1) // config.temporal_stride + 1
        seconds = torch.arange(length, dtype=torch.float32) * (config.temporal_stride / config.sample_rate_hz)
        frequencies = torch.exp(-math.log(10000.0) * torch.arange(0, width, 2, dtype=torch.float32) / width)
        phase = (2 * math.pi * seconds[:, None]) * frequencies
        sinusoid = torch.stack((phase.sin(), phase.cos()), dim=-1).flatten(1)[:, :width]
        self.register_buffer('sinusoidal_position', sinusoid, persistent=False)
        self.learned_position = nn.Parameter(torch.zeros(length, width))

    def forward(self, features: Tensor, norm_params=None) -> Tensor:
        sequence = self.project(F.gelu(self.spatial(features).squeeze(2)))
        sequence = sequence + self.dropout(F.gelu(self.temporal(sequence)))
        tokens = sequence.transpose(1, 2)
        tokens = tokens + (self.sinusoidal_position + self.learned_position).to(tokens)
        return functional_layer_norm(tokens, self.norm, norm_params, 'tokenizer.projection.norm')


class MultiScaleSpatioTemporalFrontend(nn.Module):
    def __init__(self, config: NeuralEncoderConfig):
        super().__init__()
        self.num_channels = config.num_channels
        self.num_timepoints = config.num_timepoints
        self.stem = TemporalMultiScaleStem(config)
        self.sensor_gate = ChannelSqueezeExcitation(config.num_channels, config.channel_attention_reduction)
        self.projection = SpatialProjectionStage(config)

    def forward(self, signal: Tensor, norm_params=None) -> Tensor:
        floating_tensor(signal, 'neural signal', (None, self.num_channels, self.num_timepoints))
        return self.projection(self.sensor_gate(self.stem(signal)), norm_params)


SpatioTemporalTokenizer = MultiScaleSpatioTemporalFrontend
