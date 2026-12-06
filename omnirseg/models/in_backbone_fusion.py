from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class SpatialReceptiveResidual(nn.Module):
    """Original lightweight visual residual branch used by old_fusion."""

    def __init__(self, dim: int):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(1),
            nn.ReLU(inplace=True),
            nn.Conv2d(1, 1, kernel_size=1, bias=False),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.dim = dim

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bsz, _, channels = tokens.shape
        feat = tokens.transpose(1, 2).reshape(bsz, channels, height, width)
        weight = self.gate(feat.mean(dim=1, keepdim=True))
        return (feat * weight).flatten(2).transpose(1, 2).contiguous()


class SpatialConditionAttention(nn.Module):
    """PWAM-compatible image-condition attention for old_fusion."""

    def __init__(self, feature_dim: int, condition_dim: int, num_heads: int = 8):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError(f"feature_dim={feature_dim} must be divisible by num_heads={num_heads}")
        self.feature_dim = feature_dim
        self.condition_dim = condition_dim
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.query = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.InstanceNorm1d(feature_dim))
        self.key = nn.Conv1d(condition_dim, feature_dim, 1)
        self.value = nn.Conv1d(condition_dim, feature_dim, 1)
        self.out = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.InstanceNorm1d(feature_dim))

    def forward(self, image_tokens: torch.Tensor, condition_tokens: torch.Tensor, condition_mask: torch.Tensor) -> torch.Tensor:
        bsz, spatial_tokens, _ = image_tokens.shape
        if condition_mask is None:
            condition_mask = torch.ones(condition_tokens.shape[:2], device=condition_tokens.device, dtype=torch.bool)
        condition_mask = condition_mask.to(device=condition_tokens.device).bool()

        q = self.query(image_tokens.transpose(1, 2)).transpose(1, 2)
        cond = condition_tokens.transpose(1, 2)
        k = self.key(cond)
        v = self.value(cond)

        q = q.reshape(bsz, spatial_tokens, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        k = k.reshape(bsz, self.num_heads, self.head_dim, -1)
        v = v.reshape(bsz, self.num_heads, self.head_dim, -1)

        attn = torch.matmul(q, k) * (self.head_dim ** -0.5)
        attn = attn.masked_fill(~condition_mask[:, None, None, :], -1e4)
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v.transpose(-2, -1))
        out = out.permute(0, 2, 1, 3).reshape(bsz, spatial_tokens, self.feature_dim)
        out = self.out(out.transpose(1, 2)).transpose(1, 2)
        return out


class PromptWeightedAttention(nn.Module):
    """Old generic PWAM pattern."""

    def __init__(self, feature_dim: int, condition_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.vis_project = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.GELU(), nn.Dropout(dropout))
        self.condition_attn = SpatialConditionAttention(feature_dim, condition_dim, num_heads=num_heads)
        self.project_mm = nn.Sequential(nn.Conv1d(feature_dim, feature_dim, 1), nn.GELU(), nn.Dropout(dropout))

    def forward(self, image_tokens: torch.Tensor, condition_tokens: torch.Tensor, condition_mask: torch.Tensor) -> torch.Tensor:
        vis = self.vis_project(image_tokens.transpose(1, 2))
        cond = self.condition_attn(image_tokens, condition_tokens, condition_mask).transpose(1, 2)
        fused = self.project_mm(vis * cond)
        return fused.transpose(1, 2).contiguous()


class StageConditionFusion(nn.Module):
    """old_fusion stage fusion."""

    def __init__(self, feature_dim: int, condition_dim: int, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.condition_fusion = PromptWeightedAttention(feature_dim, condition_dim, num_heads=num_heads, dropout=dropout)
        self.condition_gate = nn.Sequential(
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.Tanh(),
        )
        self.visual_residual = SpatialReceptiveResidual(feature_dim)
        self.visual_gate = nn.Sequential(
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, feature_dim, bias=False),
            nn.Tanh(),
        )

    def forward(self, image_tokens, height, width, condition_tokens, condition_mask):
        visual_residual = self.visual_residual(image_tokens, height, width)
        condition_residual = self.condition_fusion(image_tokens, condition_tokens, condition_mask)
        next_tokens = image_tokens + self.condition_gate(condition_residual) * condition_residual
        next_tokens = next_tokens + self.visual_gate(visual_residual) * visual_residual
        return next_tokens, condition_residual

    def forward_modalities(self, image_tokens, height, width, modality_tokens, modality_masks, weights):
        visual_residual = self.visual_residual(image_tokens, height, width)
        condition_residual = torch.zeros_like(image_tokens)
        used = False
        for idx, (tokens, mask) in enumerate(zip(modality_tokens, modality_masks)):
            if tokens is None or mask is None:
                continue
            residual = self.condition_fusion(image_tokens, tokens, mask)
            weight = weights[:, idx].view(-1, 1, 1).to(device=residual.device, dtype=residual.dtype)
            condition_residual = condition_residual + residual * weight
            used = True
        if not used:
            return image_tokens, image_tokens
        next_tokens = image_tokens + self.condition_gate(condition_residual) * condition_residual
        next_tokens = next_tokens + self.visual_gate(visual_residual) * visual_residual
        return next_tokens, condition_residual


class CrossScaleFeatureRefiner(nn.Module):
    """old_fusion dynamic-size cross-scale refinement."""

    def __init__(self, feature_dims: tuple[int, ...]):
        super().__init__()
        deepest = feature_dims[-1]
        self.global_proj = nn.ModuleList(nn.Conv2d(deepest, dim, 1, bias=False) for dim in feature_dims)
        self.local_proj = nn.ModuleList(nn.Conv2d(dim, dim, 1, bias=False) for dim in feature_dims)
        self.global_act = nn.ModuleList(nn.Conv2d(deepest, dim, 1, bias=False) for dim in feature_dims)
        self.norms = nn.ModuleList(nn.BatchNorm2d(dim) for dim in feature_dims)
        self.act = nn.Hardsigmoid()

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        deepest = features[-1]
        refined = []
        for feat, local_proj, global_proj, global_act, norm in zip(features, self.local_proj, self.global_proj, self.global_act, self.norms):
            global_feat = F.interpolate(global_proj(deepest), size=feat.shape[-2:], mode="bilinear", align_corners=False)
            gate = F.interpolate(self.act(global_act(deepest)), size=feat.shape[-2:], mode="bilinear", align_corners=False)
            refined.append(feat + norm(local_proj(feat) * gate + global_feat))
        return tuple(refined)


class RemoteSAMRepBlock(nn.Module):
    def __init__(self, input_channel: int = 1, output_channel: int = 1, kernel_size: int = 3, groups: int = 1, stride: int = 1):
        super().__init__()
        if kernel_size != 3:
            raise ValueError("RemoteSAMRepBlock expects kernel_size=3.")
        self.activation = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.brb_3x3 = self._conv_bn2(input_channel, output_channel, kernel_size, 1, stride, groups)
        self.brb_1x1 = self._conv_bn(input_channel, output_channel, 1, 0, stride, groups)
        self.brb_identity = nn.BatchNorm2d(input_channel) if input_channel == output_channel else None
        self.brb_3x3_2 = self._conv_bn2(input_channel, output_channel, kernel_size, 1, stride, groups)
        self.brb_1x1_2 = self._conv_bn(input_channel, output_channel, 1, 0, stride, groups)
        self.brb_identity_2 = nn.BatchNorm2d(input_channel) if input_channel == output_channel else None

    @staticmethod
    def _conv_bn(input_channel: int, output_channel: int, kernel_size: int, padding: int, stride: int, groups: int):
        return nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=kernel_size, padding=padding, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(output_channel),
        )

    @staticmethod
    def _conv_bn2(input_channel: int, output_channel: int, kernel_size: int, padding: int, stride: int, groups: int):
        return nn.Sequential(
            nn.Conv2d(input_channel, output_channel, kernel_size=1, padding=0, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(output_channel),
            nn.Conv2d(input_channel, output_channel, kernel_size=kernel_size, padding=padding, stride=stride, groups=groups, bias=False),
            nn.BatchNorm2d(output_channel),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        identity_out = 0 if self.brb_identity is None else self.brb_identity(inputs)
        out1 = self.activation(self.brb_1x1(inputs) + self.brb_3x3(inputs) + identity_out)
        identity_out_2 = 0 if self.brb_identity_2 is None else self.brb_identity_2(out1)
        out2 = self.brb_1x1_2(out1) + self.brb_3x3_2(out1) + identity_out_2
        return self.sigmoid(out2)


class RemoteSAMVariousReceptive(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.repblock = RemoteSAMRepBlock(1, 1)

    def forward(self, tokens: torch.Tensor, height: int, width: int) -> torch.Tensor:
        bsz, spatial_tokens, dim = tokens.shape
        if spatial_tokens != height * width:
            raise ValueError(f"Token count {spatial_tokens} does not match height*width={height * width}.")
        feat = tokens.view(bsz, height, width, dim).permute(0, 3, 1, 2).contiguous()
        weight = self.repblock(feat.mean(dim=1, keepdim=True))
        return (feat * weight).reshape(bsz, dim, -1).permute(0, 2, 1).contiguous()


class RemoteSAMSpatialImageLanguageAttention(nn.Module):
    def __init__(self, v_in_channels: int, l_in_channels: int, key_channels: int, value_channels: int, out_channels: int | None = None, num_heads: int = 1):
        super().__init__()
        self.v_in_channels = v_in_channels
        self.l_in_channels = l_in_channels
        self.out_channels = out_channels or value_channels
        self.key_channels = key_channels
        self.value_channels = value_channels
        self.num_heads = num_heads
        if self.key_channels % self.num_heads != 0 or self.value_channels % self.num_heads != 0:
            raise ValueError("key_channels and value_channels must be divisible by num_heads.")
        self.f_key = nn.Sequential(nn.Conv1d(self.l_in_channels, self.key_channels, kernel_size=1, stride=1))
        self.f_query = nn.Sequential(
            nn.Conv1d(self.v_in_channels, self.key_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.key_channels),
        )
        self.f_value = nn.Sequential(nn.Conv1d(self.l_in_channels, self.value_channels, kernel_size=1, stride=1))
        self.W = nn.Sequential(
            nn.Conv1d(self.value_channels, self.out_channels, kernel_size=1, stride=1),
            nn.InstanceNorm1d(self.out_channels),
        )

    def forward(self, x: torch.Tensor, l: torch.Tensor, l_mask: torch.Tensor) -> torch.Tensor:
        bsz, spatial_tokens = x.size(0), x.size(1)
        x = x.permute(0, 2, 1)
        l_mask = l_mask.permute(0, 2, 1)
        query = self.f_query(x).permute(0, 2, 1)
        key = self.f_key(l)
        value = self.f_value(l)
        key = key * l_mask
        value = value * l_mask
        num_condition_tokens = value.size(-1)
        query = query.reshape(bsz, spatial_tokens, self.num_heads, self.key_channels // self.num_heads).permute(0, 2, 1, 3)
        key = key.reshape(bsz, self.num_heads, self.key_channels // self.num_heads, num_condition_tokens)
        value = value.reshape(bsz, self.num_heads, self.value_channels // self.num_heads, num_condition_tokens)
        l_mask = l_mask.unsqueeze(1)
        sim_map = torch.matmul(query, key)
        sim_map = (self.key_channels ** -0.5) * sim_map
        sim_map = sim_map + (1e4 * l_mask - 1e4)
        sim_map = F.softmax(sim_map, dim=-1)
        out = torch.matmul(sim_map, value.permute(0, 1, 3, 2))
        out = out.permute(0, 2, 1, 3).contiguous().reshape(bsz, spatial_tokens, self.value_channels)
        out = self.W(out.permute(0, 2, 1)).permute(0, 2, 1)
        return out


class RemoteSAMPWAM(nn.Module):
    def __init__(self, dim: int, condition_dim: int = 768, num_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.vis_project = nn.Sequential(nn.Conv1d(dim, dim, 1, 1), nn.GELU(), nn.Dropout(dropout))
        self.image_lang_att = RemoteSAMSpatialImageLanguageAttention(dim, condition_dim, dim, dim, out_channels=dim, num_heads=num_heads)
        self.project_mm = nn.Sequential(nn.Conv1d(dim, dim, 1, 1), nn.GELU(), nn.Dropout(dropout))

    def forward(self, image_tokens: torch.Tensor, condition_tokens: torch.Tensor, condition_mask: torch.Tensor) -> torch.Tensor:
        if condition_mask is None:
            condition_mask = torch.ones(condition_tokens.shape[:2], device=condition_tokens.device, dtype=torch.bool)
        condition_tokens = condition_tokens.transpose(1, 2).contiguous()
        condition_mask = condition_mask.to(device=condition_tokens.device).bool().unsqueeze(-1)
        vis = self.vis_project(image_tokens.permute(0, 2, 1))
        lang = self.image_lang_att(image_tokens, condition_tokens, condition_mask).permute(0, 2, 1)
        return self.project_mm(torch.mul(vis, lang)).permute(0, 2, 1).contiguous()


class RemoteSAMStageConditionFusion(nn.Module):
    def __init__(self, feature_dim: int, condition_dim: int = 768, num_heads: int = 1, dropout: float = 0.0):
        super().__init__()
        self.condition_fusion = RemoteSAMPWAM(feature_dim, condition_dim, num_heads=num_heads, dropout=dropout)
        self.condition_gate = nn.Sequential(nn.Linear(feature_dim, feature_dim, bias=False), nn.ReLU(inplace=True), nn.Linear(feature_dim, feature_dim, bias=False), nn.Tanh())
        self.visual_residual = RemoteSAMVariousReceptive(feature_dim)
        self.visual_gate = nn.Sequential(nn.Linear(feature_dim, feature_dim, bias=False), nn.ReLU(inplace=True), nn.Linear(feature_dim, feature_dim, bias=False), nn.Tanh())

    def forward(self, image_tokens, height, width, condition_tokens, condition_mask):
        visual_residual = self.visual_residual(image_tokens, height, width)
        condition_residual = self.condition_fusion(image_tokens, condition_tokens, condition_mask)
        next_tokens = image_tokens + self.condition_gate(condition_residual) * condition_residual
        next_tokens = next_tokens + self.visual_gate(visual_residual) * visual_residual
        return next_tokens, condition_residual

    def forward_modalities(self, image_tokens, height, width, modality_tokens, modality_masks, weights):
        visual_residual = self.visual_residual(image_tokens, height, width)
        condition_residual = torch.zeros_like(image_tokens)
        used = False
        for idx, (tokens, mask) in enumerate(zip(modality_tokens, modality_masks)):
            if tokens is None or mask is None:
                continue
            residual = self.condition_fusion(image_tokens, tokens, mask)
            weight = weights[:, idx].view(-1, 1, 1).to(device=residual.device, dtype=residual.dtype)
            condition_residual = condition_residual + residual * weight
            used = True
        if not used:
            return image_tokens, image_tokens
        next_tokens = image_tokens + self.condition_gate(condition_residual) * condition_residual
        next_tokens = next_tokens + self.visual_gate(visual_residual) * visual_residual
        return next_tokens, condition_residual


class RemoteSAMHSigmoid(nn.Module):
    def __init__(self, inplace: bool = True):
        super().__init__()
        self.relu = nn.ReLU6(inplace=inplace)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(x + 3) / 6


class RemoteSAMLinearBN(nn.Sequential):
    def __init__(self, in_features: int, out_features: int, bn_weight_init: float = 1):
        super().__init__()
        self.add_module("c", nn.Linear(in_features, out_features, bias=False))
        bn = nn.BatchNorm1d(out_features)
        nn.init.constant_(bn.weight, bn_weight_init)
        nn.init.constant_(bn.bias, 0)
        self.add_module("bn", bn)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        linear, bn = self._modules.values()
        x = linear(x)
        return bn(x.flatten(0, 1)).reshape_as(x)


class RemoteSAMResidual(nn.Module):
    def __init__(self, module: nn.Module):
        super().__init__()
        self.module = module

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.module(x)


class RemoteSAMScaleAwareGate(nn.Module):
    def __init__(self, inp: int, oup: int):
        super().__init__()
        self.local_embedding = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(oup)
        self.global_embedding = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn2 = nn.BatchNorm2d(oup)
        self.global_act = nn.Conv2d(inp, oup, kernel_size=1)
        self.bn3 = nn.BatchNorm2d(oup)
        self.act = RemoteSAMHSigmoid()

    def forward(self, x_l: torch.Tensor, x_g: torch.Tensor) -> torch.Tensor:
        _, _, height, width = x_l.shape
        local_feat = self.bn1(self.local_embedding(x_l))
        global_feat = self.bn2(self.global_embedding(x_g))
        global_feat = F.interpolate(global_feat, size=(height, width), mode="bilinear", align_corners=False)
        global_act = self.bn3(self.global_act(x_g))
        sig_act = F.interpolate(self.act(global_act), size=(height, width), mode="bilinear", align_corners=False)
        return local_feat * sig_act + global_feat


class RemoteSAMAttention(nn.Module):
    def __init__(self, dim: int, img_shape: int = 784, att_shape: int = 1080, key_dim: int = 32, num_heads: int = 8, attn_ratio: int = 2):
        super().__init__()
        self.num_heads = num_heads
        self.scale = key_dim ** -0.5
        self.key_dim = key_dim
        self.img_shape = img_shape
        self.nh_kd = key_dim * num_heads
        self.d = int(attn_ratio * key_dim)
        self.dh = int(attn_ratio * key_dim) * num_heads
        self.qkv = RemoteSAMLinearBN(dim, self.dh + self.nh_kd * 2)
        self.parallel_conv = nn.Sequential(nn.Hardswish(inplace=False), nn.Conv2d(self.dh, self.dh, kernel_size=3, padding=1, groups=self.dh))
        self.to_out = nn.Linear(self.dh, dim)
        self.proj = nn.Linear(att_shape, img_shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, tokens, _ = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.view(bsz, tokens, self.num_heads, -1).split([self.key_dim, self.key_dim, self.d], dim=3)
        q = q.permute(0, 2, 1, 3)
        k = k.permute(0, 2, 1, 3)
        v = v.permute(0, 2, 1, 3)
        v0 = v[:, :, : self.img_shape, :]
        side = int(self.img_shape ** 0.5)
        v0 = v0.reshape(bsz, self.dh, side, -1)
        v_conv = self.parallel_conv(v0).flatten(2)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        x = (attn @ v).transpose(1, 2).reshape(bsz, -1, tokens)
        x = self.proj(x) + v_conv
        return self.to_out(x.permute(0, 2, 1))


class RemoteSAMCrossScaleAttention(nn.Module):
    def __init__(self, dim: int, img_shape: int = 784, att_shape: int = 1080):
        super().__init__()
        self.img_side = int(img_shape ** 0.5)
        self.bn1 = nn.BatchNorm2d(dim)
        self.DWConv1 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=3, stride=2, padding=1, groups=dim), nn.BatchNorm2d(dim))
        self.DWConv2 = nn.Sequential(nn.Conv2d(dim, dim, kernel_size=5, stride=3, padding=2, groups=dim), nn.BatchNorm2d(dim))
        self.attention = RemoteSAMAttention(dim, img_shape, att_shape)
        self.bn4 = nn.BatchNorm2d(dim)
        self.activate = nn.Hardswish()
        self.conv = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.bn1(x)
        if x0.shape[-2:] != (self.img_side, self.img_side):
            raise ValueError(
                "rmsin_fusion uses RemoteSAM original CIM and expects the deepest feature to be "
                f"{self.img_side}x{self.img_side}; got {tuple(x0.shape[-2:])}. Use image_size=896 or old_fusion."
            )
        x1 = self.DWConv1(x0)
        x2 = self.DWConv2(x0)
        x0_flat = x0.view(x0.shape[0], x0.shape[1], -1)
        x1_flat = x1.view(x1.shape[0], x1.shape[1], -1)
        x2_flat = x2.view(x2.shape[0], x2.shape[1], -1)
        attn = torch.cat((x0_flat, x1_flat, x2_flat), dim=2).permute(0, 2, 1)
        attn = self.attention(attn).permute(0, 2, 1).contiguous().view(x0.shape[0], x0.shape[1], self.img_side, self.img_side)
        return self.conv(self.activate(self.bn4(attn)))


class RemoteSAMFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(dim)
        self.conv1 = nn.Conv2d(dim, hidden_dim, 1)
        self.bn2 = nn.BatchNorm2d(hidden_dim)
        self.conv2 = nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1, groups=dim)
        self.relu = nn.ReLU6()
        self.conv3 = nn.Conv2d(hidden_dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv3(self.relu(self.conv2(self.bn2(self.conv1(self.bn1(x))))))


class RemoteSAMIntraFeedForward(nn.Module):
    def __init__(self, channels: tuple[int, ...], mlp_ratio: int = 2):
        super().__init__()
        self.channels = [channel // 4 for channel in channels]
        self.ff1 = RemoteSAMResidual(RemoteSAMFeedForward(self.channels[0], mlp_ratio * self.channels[0]))
        self.ff2 = RemoteSAMResidual(RemoteSAMFeedForward(self.channels[1], mlp_ratio * self.channels[1]))
        self.ff3 = RemoteSAMResidual(RemoteSAMFeedForward(self.channels[2], mlp_ratio * self.channels[2]))
        self.ff4 = RemoteSAMResidual(RemoteSAMFeedForward(self.channels[3], mlp_ratio * self.channels[3]))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2, x3, x4 = x.split(self.channels, dim=1)
        return torch.cat([self.ff1(x1), self.ff2(x2), self.ff3(x3), self.ff4(x4)], dim=1)


class RemoteSAMCIMBlock(nn.Module):
    def __init__(self, dim: int, channels: tuple[int, ...], mlp_ratio: int = 2):
        super().__init__()
        self.csa1 = RemoteSAMResidual(RemoteSAMCrossScaleAttention(dim))
        self.intra_ff = RemoteSAMResidual(RemoteSAMIntraFeedForward(channels, mlp_ratio))
        self.csa2 = RemoteSAMResidual(RemoteSAMCrossScaleAttention(dim))
        self.ff = RemoteSAMResidual(RemoteSAMFeedForward(dim, dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.csa1(x)
        x = self.intra_ff(x)
        x = self.csa2(x)
        return self.ff(x)


class RemoteSAMPyramidPoolAgg(nn.Module):
    def __init__(self, stride: int):
        super().__init__()
        self.stride = stride

    def forward(self, inputs: tuple[torch.Tensor, ...]) -> torch.Tensor:
        _, _, height, width = inputs[-1].shape
        height = (height - 1) // self.stride + 1
        width = (width - 1) // self.stride + 1
        return torch.cat([F.adaptive_avg_pool2d(inp, (height, width)) for inp in inputs], dim=1)


class RemoteSAMCIM(nn.Module):
    def __init__(self, feature_dims: tuple[int, ...] = (128, 256, 512, 1024), num_layers: int = 1, downsample: int = 1):
        super().__init__()
        total_dim = sum(feature_dims)
        hidden_dim = total_dim // 4
        self.channels = tuple(feature_dims)
        self.down_channel = nn.Conv2d(total_dim, hidden_dim, 1)
        self.up_channel = nn.Conv2d(hidden_dim, total_dim, 1)
        self.pool = RemoteSAMPyramidPoolAgg(stride=downsample)
        self.block = nn.ModuleList([RemoteSAMCIMBlock(hidden_dim, self.channels) for _ in range(num_layers)])
        self.bn = nn.BatchNorm2d(hidden_dim)
        self.fusion = nn.ModuleList([RemoteSAMScaleAwareGate(channel, channel) for channel in self.channels])

    def forward(self, features: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, ...]:
        out = self.pool(features)
        out = self.down_channel(out)
        for layer in self.block:
            out = layer(out)
        out = self.bn(out)
        out = self.up_channel(out)
        split_features = out.split(self.channels, dim=1)
        return tuple(gate(before, after) for gate, before, after in zip(self.fusion, features, split_features))
