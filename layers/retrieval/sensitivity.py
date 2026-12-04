from __future__ import annotations

import math
from collections.abc import Callable

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...backbones.neural.channel_topology import ChannelTopologyEmbedding
from ...config import AnalysisConfig
from ...structures import PerturbationSensitivityReport
from ..common.norm import accumulation_dtype
from ..common.validation import booleans, finite_numbers, floating_tensor, positive_ints


class SpatioTemporalSensitivityAnalyzer(nn.Module):
    def __init__(self, sample_rate_hz: float, config: AnalysisConfig):
        super().__init__()
        finite_numbers(0, False, sample_rate_hz=sample_rate_hz)
        self.sample_rate_hz = sample_rate_hz
        self.config = config

    def _electrode_span(self, num_timepoints: int) -> tuple[int, int]:
        return 0, min(num_timepoints, math.ceil(self.sample_rate_hz))

    def time_windows(self, num_timepoints: int) -> tuple[tuple[int, int], ...]:
        positive_ints(num_timepoints=num_timepoints)
        step = self.sample_rate_hz * self.config.window_ms
        bounds = []
        start = 0
        while start < num_timepoints:
            tick = math.floor(start * 1000 / step) + 1
            end = min(num_timepoints, max(start + 1, math.ceil(tick * step / 1000)))
            bounds.append((start, end))
            start = end
        return tuple(bounds)

    @staticmethod
    def _matched_cosines(encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor, targets: Tensor) -> Tensor:
        encoded = encode_neural_fn(signals)
        floating_tensor(encoded, 'encoded neural signals', targets.shape)
        if encoded.device != targets.device:
            raise ValueError('encoded signals and targets must share a device')
        dtype = torch.promote_types(accumulation_dtype(encoded), accumulation_dtype(targets))
        return (F.normalize(encoded.to(dtype), dim=1) * F.normalize(targets.to(dtype), dim=1)).sum(dim=1)

    def _baseline(self, encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor,
                  targets: Tensor, chunk_size: int) -> Tensor:
        positive_ints(chunk_size=chunk_size)
        floating_tensor(signals, 'neural signals', (None, None, None))
        floating_tensor(targets, 'matched visual embeddings', (signals.size(0), None))
        if signals.device != targets.device:
            raise ValueError('signals and visual embeddings must share a device')
        return torch.cat([self._matched_cosines(encode_neural_fn, signals[start:start + chunk_size],
                                                targets[start:start + chunk_size])
                          for start in range(0, signals.size(0), chunk_size)])

    def _occlusion_scores(self, encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor,
                          targets: Tensor, baseline: Tensor, bounds: tuple[int, int], chunk_size: int) -> Tensor:
        concepts, channels, _ = signals.shape
        scores = baseline.new_empty((concepts * channels,))
        left, right = bounds
        for start in range(0, scores.numel(), chunk_size):
            stop = min(start + chunk_size, scores.numel())
            conditions = torch.arange(start, stop, device=signals.device)
            owners = conditions // channels
            electrodes = conditions % channels
            masked = signals.index_select(0, owners)
            rows = torch.arange(stop - start, device=signals.device)
            masked[rows, electrodes, left:right] = 0
            cosines = self._matched_cosines(encode_neural_fn, masked, targets.index_select(0, owners))
            scores[start:stop] = baseline.index_select(0, owners) - cosines
        return scores.view(concepts, channels)

    @torch.no_grad()
    def electrode_perturbation(self, encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor,
                               target_visual_embeddings: Tensor, *, chunk_size: int = 64) -> Tensor:
        baseline = self._baseline(encode_neural_fn, signals, target_visual_embeddings, chunk_size)
        return self._occlusion_scores(encode_neural_fn, signals, target_visual_embeddings, baseline,
                                      self._electrode_span(signals.size(2)), chunk_size)

    @torch.no_grad()
    def window_perturbation(self, encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor,
                            target_visual_embeddings: Tensor, *, chunk_size: int = 64
                            ) -> tuple[tuple[tuple[int, int], ...], Tensor]:
        baseline = self._baseline(encode_neural_fn, signals, target_visual_embeddings, chunk_size)
        bounds = self.time_windows(signals.size(2))
        scores = baseline.new_empty((signals.size(0), len(bounds), signals.size(1)))
        for window, span in enumerate(bounds):
            scores[:, window] = self._occlusion_scores(encode_neural_fn, signals, target_visual_embeddings,
                                                       baseline, span, chunk_size)
        return bounds, scores

    @torch.no_grad()
    def bootstrap_confidence_intervals(self, scores: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if not isinstance(scores, Tensor) or not scores.is_floating_point():
            raise TypeError('bootstrap scores must be floating-point observations')
        if scores.ndim == 0 or scores.numel() == 0:
            raise ValueError('bootstrap scores require a nonempty concept axis and nonempty features')
        concepts = scores.size(0)
        values = scores.to(accumulation_dtype(scores)).reshape(concepts, -1)
        shape = scores.shape[1:]
        if concepts == 1:
            estimate = values[0].reshape(shape).clone()
            return estimate, estimate.clone(), estimate.clone()
        minima, maxima = torch.aminmax(values, dim=0)
        constant = minima == maxima
        mean = torch.where(constant, values[0], values.mean(dim=0))
        low, high = mean.clone(), mean.clone()
        varying = (~constant).nonzero(as_tuple=True)[0]
        samples = self.config.bootstrap_samples
        tail = (1 - self.config.confidence_level) / 2
        quantiles = values.new_tensor((tail, 1 - tail))
        draw_block = min(64, max(1, 65536 // concepts))
        feature_block = max(1, 1048576 // max(samples, concepts))
        for first in range(0, varying.numel(), feature_block):
            columns = varying[first:first + feature_block]
            features = values.index_select(1, columns)
            means = values.new_empty((samples, features.size(1)))
            generator = torch.Generator(device=values.device).manual_seed(self.config.bootstrap_seed)
            for start in range(0, samples, draw_block):
                size = min(draw_block, samples - start)
                draws = torch.randint(concepts, (size, concepts), generator=generator, device=values.device)
                weights = values.new_zeros((size, concepts))
                weights.scatter_add_(1, draws, torch.ones_like(weights))
                with torch.autocast(device_type=values.device.type, enabled=False):
                    means[start:start + size] = (weights @ features) / concepts
            lower, upper = torch.quantile(means, quantiles, dim=0).unbind(0)
            low.index_copy_(0, columns, lower)
            high.index_copy_(0, columns, upper)
        return mean.reshape(shape), low.reshape(shape), high.reshape(shape)

    @staticmethod
    def pool_regions(channel_scores: Tensor, channel_topology: ChannelTopologyEmbedding) -> dict[str, Tensor]:
        channels = len(channel_topology.channel_names)
        if not isinstance(channel_scores, Tensor) or channel_scores.ndim not in (1, 2):
            raise ValueError('regional scores require a channel vector or a window-by-channel matrix')
        shape = (channels,) if channel_scores.ndim == 1 else (None, channels)
        floating_tensor(channel_scores, 'channel sensitivity', shape)
        values = channel_scores.to(accumulation_dtype(channel_scores))
        regions = {}
        for name in channel_topology.region_names:
            indices = channel_topology.region_indices(name).to(device=values.device)
            if indices.numel():
                regions[name] = values.index_select(-1, indices).mean(dim=-1)
            else:
                regions[name] = values.new_full(values.shape[:-1], float('nan'))
        return regions

    @torch.no_grad()
    def analyze(self, encode_neural_fn: Callable[[Tensor], Tensor], signals: Tensor,
                target_visual_embeddings: Tensor, channel_topology: ChannelTopologyEmbedding, *,
                include_windows: bool = True, chunk_size: int = 64) -> PerturbationSensitivityReport:
        booleans(include_windows=include_windows)
        channel_names = tuple(channel_topology.channel_names)
        floating_tensor(signals, 'neural signals', (None, len(channel_names), None))
        baseline = self._baseline(encode_neural_fn, signals, target_visual_embeddings, chunk_size)
        electrode_span = self._electrode_span(signals.size(2))
        electrode = self._occlusion_scores(encode_neural_fn, signals, target_visual_embeddings,
                                          baseline, electrode_span, chunk_size)
        mean, low, high = self.bootstrap_confidence_intervals(electrode)
        regions = self.pool_regions(mean, channel_topology)
        bounds = self.time_windows(signals.size(2)) if include_windows else ()
        window_scores = None
        if bounds:
            window_scores = mean.new_empty((len(bounds), len(channel_names)))
            for window, span in enumerate(bounds):
                if span == electrode_span:
                    window_scores[window] = mean
                else:
                    window_scores[window] = self._occlusion_scores(encode_neural_fn, signals, target_visual_embeddings,
                                                                   baseline, span, chunk_size).mean(dim=0)
        bounds_ms = tuple((left * 1000 / self.sample_rate_hz, right * 1000 / self.sample_rate_hz)
                          for left, right in bounds)
        window_regions = None if window_scores is None else self.pool_regions(window_scores, channel_topology)
        return PerturbationSensitivityReport(channel_names=channel_names, channel_scores=mean, channel_ci_low=low,
                                             channel_ci_high=high, window_bounds_ms=bounds_ms,
                                             window_channel_scores=window_scores, regional_scores=regions,
                                             baseline_scores=baseline, window_regional_scores=window_regions)
