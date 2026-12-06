from __future__ import annotations

import torch
from torch import nn


class ModalityTokenFusion(nn.Module):
    def __init__(self, embed_dim: int = 256, mode: str = "dynamic", dropout: float = 0.0):
        super().__init__()
        if mode not in {"concat", "dynamic"}:
            raise ValueError("gate mode must be 'concat' or 'dynamic'.")
        self.mode = mode
        self.embed_dim = embed_dim
        self.gate = nn.Sequential(
            nn.LayerNorm(embed_dim * 3),
            nn.Linear(embed_dim * 3, embed_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, 3),
        )

    def forward(self, text=None, audio=None, visual=None, text_mask=None, audio_mask=None, visual_mask=None):
        prepared = self.prepare_modalities(text, audio, visual, text_mask, audio_mask, visual_mask)
        tokens = prepared["tokens"]
        masks = prepared["masks"]
        present = prepared["present"]

        if self.mode == "dynamic":
            weights = self.compute_weights(prepared)
        else:
            weights = present.float()
            weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1.0)

        output_tokens = []
        output_masks = []
        for tok, mask in zip(tokens, masks):
            if tok is None:
                continue
            output_tokens.append(tok)
            output_masks.append(mask)

        if not output_tokens:
            raise ValueError("No present modalities after masking.")
        return torch.cat(output_tokens, dim=1), torch.cat(output_masks, dim=1), weights

    def prepare_modalities(self, text=None, audio=None, visual=None, text_mask=None, audio_mask=None, visual_mask=None):
        raw_tokens = [text, audio, visual]
        raw_masks = [text_mask, audio_mask, visual_mask]
        device = self._find_device(raw_tokens)
        if device is None:
            raise ValueError("At least one modality token tensor is required.")

        batch_size = self._batch_size(raw_tokens)
        embed_dim = self.embed_dim
        present = []
        summaries = []
        typed_tokens = []
        typed_masks = []
        for idx, (tok, mask) in enumerate(zip(raw_tokens, raw_masks)):
            if tok is None:
                present.append(torch.zeros(batch_size, device=device, dtype=torch.bool))
                summaries.append(torch.zeros(batch_size, embed_dim, device=device))
                typed_tokens.append(None)
                typed_masks.append(None)
                continue
            if mask is None:
                mask = torch.ones(tok.shape[:2], device=tok.device, dtype=torch.bool)
            mask = mask.to(device=tok.device).bool()
            present.append(mask.any(dim=1).to(device=device))
            summaries.append(self._masked_mean(tok, mask).to(device=device))
            typed_tokens.append(tok)
            typed_masks.append(mask)

        return {
            "tokens": typed_tokens,
            "masks": typed_masks,
            "present": torch.stack(present, dim=1),
            "summaries": torch.cat(summaries, dim=-1),
        }

    def compute_weights(self, prepared):
        gate_logits = self.gate(prepared["summaries"])
        gate_logits = gate_logits.masked_fill(~prepared["present"], -1e4)
        return gate_logits.softmax(dim=-1)

    def _masked_mean(self, tokens, mask):
        denom = mask.sum(dim=1, keepdim=True).clamp_min(1).to(dtype=tokens.dtype)
        return (tokens * mask.unsqueeze(-1).to(dtype=tokens.dtype)).sum(dim=1) / denom

    def _find_device(self, tokens):
        for token in tokens:
            if token is not None:
                return token.device
        return None

    def _batch_size(self, tokens):
        for token in tokens:
            if token is not None:
                return token.shape[0]
        raise ValueError("No tokens.")


class TargetConditionCrossAttention(nn.Module):
    def __init__(self, feature_dims=(128, 256, 512, 1024), condition_dim: int = 256, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.layers = nn.ModuleList(
            CrossAttentionLevel(dim, condition_dim, num_heads=num_heads, dropout=dropout) for dim in feature_dims
        )

    def forward(self, features, condition_tokens, condition_mask):
        return tuple(layer(feat, condition_tokens, condition_mask) for layer, feat in zip(self.layers, features))

    def forward_modalities(self, features, modality_tokens, modality_masks, weights):
        fused = [torch.zeros_like(feat) for feat in features]
        used_any = False
        for modality_idx, (tokens, mask) in enumerate(zip(modality_tokens, modality_masks)):
            if tokens is None or mask is None:
                continue
            conditioned = self.forward(features, tokens, mask)
            weight = weights[:, modality_idx].view(-1, 1, 1, 1).to(device=features[0].device, dtype=features[0].dtype)
            for level, feat in enumerate(conditioned):
                fused[level] = fused[level] + feat * weight.to(device=feat.device, dtype=feat.dtype)
            used_any = True
        if not used_any:
            raise ValueError("No modality tokens available for dynamic cross-attention fusion.")
        return tuple(fused)


class CrossAttentionLevel(nn.Module):
    def __init__(self, feature_dim: int, condition_dim: int = 256, num_heads: int = 8, dropout: float = 0.0):
        super().__init__()
        self.norm_q = nn.LayerNorm(feature_dim)
        self.attn = nn.MultiheadAttention(
            feature_dim,
            num_heads,
            dropout=dropout,
            kdim=condition_dim,
            vdim=condition_dim,
            batch_first=True,
        )
        self.norm_out = nn.LayerNorm(feature_dim)
        self.ffn = nn.Sequential(nn.Linear(feature_dim, feature_dim * 4), nn.GELU(), nn.Dropout(dropout), nn.Linear(feature_dim * 4, feature_dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, feature, condition_tokens, condition_mask):
        bsz, channels, height, width = feature.shape
        query = feature.flatten(2).transpose(1, 2)
        attn_out = self.attn(
            self.norm_q(query),
            condition_tokens,
            condition_tokens,
            key_padding_mask=~condition_mask.bool(),
        )[0]
        query = query + self.drop(attn_out)
        query = self.norm_out(query + self.drop(self.ffn(query)))
        return query.transpose(1, 2).reshape(bsz, channels, height, width).contiguous()
