from __future__ import annotations

import torch
from torch import Tensor, nn

from ..common.validation import floating_tensor, positive_ints


class NeuralTrialAggregator(nn.Module):
    @staticmethod
    def average_regular_trials(trials: Tensor) -> Tensor:
        floating_tensor(trials, 'repeated neural signals', (None, None, None, None))
        return trials.mean(dim=1, dtype=torch.float32).to(trials.dtype)

    @staticmethod
    def average_grouped_trials(signals: Tensor, group_ids: Tensor, num_groups: int | None = None) -> Tensor:
        floating_tensor(signals, 'neural trials', (None, None, None))
        if not isinstance(group_ids, Tensor) or group_ids.dtype not in (torch.int32, torch.int64):
            raise TypeError('group_ids must contain integer indices')
        if group_ids.shape != (signals.size(0),) or group_ids.device != signals.device:
            raise ValueError('expected one group index per trial on the signal device')
        indices = group_ids.long()
        if num_groups is None:
            num_groups = int(indices.max()) + 1
        positive_ints(num_groups=num_groups)
        if num_groups > signals.size(0):
            raise ValueError('the number of nonempty groups cannot exceed the trial count')
        if bool(((indices < 0) | (indices >= num_groups)).any()):
            raise ValueError('group indices are out of range')
        counts = torch.bincount(indices, minlength=num_groups)
        if bool((counts == 0).any()):
            raise ValueError('each requested group must contain at least one trial')
        sums = signals.new_zeros((num_groups, signals.size(1), signals.size(2)), dtype=torch.float32)
        sums.index_add_(0, indices, signals.float())
        return (sums / counts.view(-1, 1, 1)).to(signals.dtype)

    @staticmethod
    def split_half_consistency(trials: Tensor) -> Tensor:
        floating_tensor(trials, 'repeated neural signals', (None, None, None, None))
        if trials.size(1) < 2:
            raise ValueError('split-half consistency requires at least two trials per concept')
        first = trials[:, ::2].mean(dim=1, dtype=torch.float32).flatten(1)
        second = trials[:, 1::2].mean(dim=1, dtype=torch.float32).flatten(1)

        def centered_unit(profile: Tensor) -> Tensor:
            shifted = profile - profile[:, :1]
            centered = shifted - shifted.mean(dim=1, keepdim=True)
            norm = torch.linalg.vector_norm(centered, dim=1, keepdim=True)
            return centered / norm.masked_fill(norm == 0, float('nan'))

        return (centered_unit(first) * centered_unit(second)).sum(dim=1).clamp(-1, 1)
