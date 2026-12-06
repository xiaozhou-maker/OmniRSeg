from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def resize_mask(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    return F.interpolate(mask.float(), size=size, mode="nearest").clamp_(0, 1)


class VisualTokenEncoder(nn.Module):
    """Convert cropped visual prompt features into compact condition tokens."""

    def __init__(
        self,
        feature_dims: tuple[int, ...] = (256, 512, 1024),
        condition_dim: int = 768,
        token_grid: int = 2,
        local_stages: tuple[int, ...] = (1, 2),
        use_global_token: bool = True,
    ):
        super().__init__()
        self.feature_dims = tuple(feature_dims)
        self.condition_dim = condition_dim
        self.token_grid = token_grid
        self.local_stages = tuple(local_stages)
        self.use_global_token = use_global_token

        self.projections = nn.ModuleDict(
            {str(stage): nn.Linear(self.feature_dims[stage - 1], condition_dim) for stage in self.local_stages}
        )
        self.global_projection = nn.Linear(self.feature_dims[-1], condition_dim) if use_global_token else None

    @staticmethod
    def _masked_pool(feature: torch.Tensor, mask: torch.Tensor, grid: int) -> tuple[torch.Tensor, torch.Tensor]:
        pooled_feature = F.adaptive_avg_pool2d(feature * mask, (grid, grid))
        pooled_mask = F.adaptive_avg_pool2d(mask, (grid, grid))
        pooled_feature = pooled_feature / pooled_mask.clamp_min(1e-4)
        valid = pooled_mask.flatten(2).squeeze(1) > 1e-3
        return pooled_feature.flatten(2).transpose(1, 2), valid

    @staticmethod
    def _global_token(feature: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        denom = mask.sum((2, 3), keepdim=True).clamp_min(1.0)
        token = (feature * mask).sum((2, 3), keepdim=True) / denom
        token = token.flatten(2).transpose(1, 2)
        valid = (denom.flatten(1) > 1.0).squeeze(-1)
        return token, valid.unsqueeze(1)

    def forward(self, support_features, support_mask, support_valid: torch.Tensor | None = None):
        tokens = []
        masks = []

        for stage in self.local_stages:
            feature = support_features[stage]
            mask = resize_mask(support_mask, feature.shape[-2:])
            stage_tokens, stage_valid = self._masked_pool(feature, mask, self.token_grid)
            stage_tokens = self.projections[str(stage)](stage_tokens)
            tokens.append(stage_tokens)
            masks.append(stage_valid)

        if self.use_global_token:
            feature = support_features[3]
            mask = resize_mask(support_mask, feature.shape[-2:])
            global_token, global_valid = self._global_token(feature, mask)
            global_token = self.global_projection(global_token)
            tokens.append(global_token)
            masks.append(global_valid)

        tokens = torch.cat(tokens, dim=1)
        masks = torch.cat(masks, dim=1)
        if support_valid is not None:
            valid = support_valid.bool().view(-1, 1, 1)
            tokens = tokens * valid.to(dtype=tokens.dtype)
            masks = masks & valid.squeeze(-1)
        return tokens, masks
