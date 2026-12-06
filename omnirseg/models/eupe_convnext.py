from __future__ import annotations

from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .in_backbone_fusion import CrossScaleFeatureRefiner, RemoteSAMCIM, RemoteSAMStageConditionFusion, StageConditionFusion


class LayerNorm2d(nn.Module):
    def __init__(self, channels: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(channels))
        self.bias = nn.Parameter(torch.zeros(channels))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 3, 1)
        x = F.layer_norm(x, (x.shape[-1],), self.weight, self.bias, self.eps)
        return x.permute(0, 3, 1, 2).contiguous()


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, layer_scale_init_value: float = 1e-6):
        super().__init__()
        self.dwconv = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = nn.Parameter(layer_scale_init_value * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        x = self.dwconv(x).permute(0, 2, 3, 1)
        x = self.norm(x)
        x = self.pwconv1(x)
        x = F.gelu(x)
        x = self.pwconv2(x)
        x = (self.gamma * x).permute(0, 3, 1, 2).contiguous()
        return shortcut + x


class EUPEConvNeXtB(nn.Module):
    """EUPE ConvNeXt-B encoder matching the checkpoint contract.

    The local EUPE-ConvNeXt-B checkpoint uses ConvNeXt-B dims [128, 256, 512,
    1024] and depths [3, 3, 27, 3]. The returned tuple is ordered as
    (c1, c2, c3, c4), which is the order expected by the decoder.
    """

    dims = (128, 256, 512, 1024)
    depths = (3, 3, 27, 3)

    def __init__(
        self,
        weights_path: str | Path | None = None,
        strict_backbone: bool = True,
        condition_dim: int = 256,
        use_in_backbone_fusion: bool = False,
        condition_num_heads: int = 8,
        condition_dropout: float = 0.0,
        use_cross_scale_refiner: bool = True,
        in_backbone_fusion_type: str = "old_fusion",
    ):
        super().__init__()
        self.downsample_layers = nn.ModuleList()
        self.downsample_layers.append(nn.Sequential(nn.Conv2d(3, self.dims[0], 4, stride=4), LayerNorm2d(self.dims[0])))
        for idx in range(3):
            self.downsample_layers.append(
                nn.Sequential(LayerNorm2d(self.dims[idx]), nn.Conv2d(self.dims[idx], self.dims[idx + 1], 2, stride=2))
            )
        self.stages = nn.ModuleList(
            nn.Sequential(*[ConvNeXtBlock(dim) for _ in range(depth)])
            for dim, depth in zip(self.dims, self.depths)
        )
        self.norm = nn.LayerNorm(self.dims[-1], eps=1e-6)
        self.norms = nn.ModuleList([nn.LayerNorm(dim, eps=1e-6) for dim in self.dims])
        if in_backbone_fusion_type not in {"old_fusion", "rmsin_fusion"}:
            raise ValueError("in_backbone_fusion_type must be 'old_fusion' or 'rmsin_fusion'.")
        self.use_in_backbone_fusion = use_in_backbone_fusion
        self.in_backbone_fusion_type = in_backbone_fusion_type
        stage_fusion_cls = RemoteSAMStageConditionFusion if in_backbone_fusion_type == "rmsin_fusion" else StageConditionFusion
        refiner_cls = RemoteSAMCIM if in_backbone_fusion_type == "rmsin_fusion" else CrossScaleFeatureRefiner
        self.stage_fusions = nn.ModuleList(
            stage_fusion_cls(dim, condition_dim, num_heads=condition_num_heads, dropout=condition_dropout)
            for dim in self.dims
        ) if use_in_backbone_fusion else None
        self.cross_scale_refiner = refiner_cls(self.dims) if use_in_backbone_fusion and use_cross_scale_refiner else None
        if weights_path is not None:
            self.load_eupe_weights(weights_path, strict_backbone=strict_backbone)

    def load_eupe_weights(self, weights_path: str | Path, strict_backbone: bool = True) -> None:
        state = torch.load(str(weights_path), map_location="cpu")
        allowed_prefixes = ("downsample_layers.", "stages.", "norm.", "norms.")
        state = {k: v for k, v in state.items() if k.startswith(allowed_prefixes)}
        msg = self.load_state_dict(state, strict=False)
        if strict_backbone:
            unexpected = [k for k in msg.unexpected_keys if k.startswith(("downsample_layers.", "stages."))]
            missing = [k for k in msg.missing_keys if k.startswith(("downsample_layers.", "stages."))]
            if missing or unexpected:
                raise RuntimeError(f"EUPE ConvNeXt-B weight mismatch. missing={missing[:8]}, unexpected={unexpected[:8]}")

    def forward(
        self,
        x: torch.Tensor,
        condition_tokens: torch.Tensor | None = None,
        condition_mask: torch.Tensor | None = None,
        modality_tokens: list[torch.Tensor | None] | None = None,
        modality_masks: list[torch.Tensor | None] | None = None,
        modality_weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        outputs = []
        use_condition = self.use_in_backbone_fusion and (
            condition_tokens is not None or (modality_tokens is not None and modality_weights is not None)
        )
        for idx, (downsample, stage, norm) in enumerate(zip(self.downsample_layers, self.stages, self.norms)):
            x = stage(downsample(x))
            bsz, channels, height, width = x.shape
            tokens = x.flatten(2).transpose(1, 2)
            out_tokens = tokens
            fuse_this_stage = use_condition
            if fuse_this_stage:
                if modality_tokens is not None and modality_weights is not None:
                    tokens, out_tokens = self.stage_fusions[idx].forward_modalities(
                        tokens, height, width, modality_tokens, modality_masks or [], modality_weights
                    )
                else:
                    tokens, out_tokens = self.stage_fusions[idx](tokens, height, width, condition_tokens, condition_mask)
                x = tokens.transpose(1, 2).reshape(bsz, channels, height, width).contiguous()
            out_tokens = norm(out_tokens)
            outputs.append(out_tokens.transpose(1, 2).reshape(bsz, channels, height, width).contiguous())
        outputs = tuple(outputs)
        if use_condition and self.cross_scale_refiner is not None:
            outputs = self.cross_scale_refiner(outputs)
        return outputs
