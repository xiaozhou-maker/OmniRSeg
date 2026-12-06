from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from omnirseg.models.audio_encoder import HubertAudioTokenEncoder
from omnirseg.models.decoder import SegmentationDecoder
from omnirseg.models.eupe_convnext import EUPEConvNeXtB
from omnirseg.models.fusion import ModalityTokenFusion, TargetConditionCrossAttention
from omnirseg.models.text_encoder import TextTokenEncoder


from omnirseg.models.visual_token_encoder import VisualTokenEncoder


class OmniRSegModel(nn.Module):
    def __init__(
        self,
        eupe_weights: str,
        text_model_path: str,
        audio_model_path: str | None = None,
        audio_encoder_type: str = "hubert",
        audio_num_tokens: int = 4,
        audio_encoder_dtype: str | None = None,
        audio_keep_sequence: bool = False,
        audio_max_condition_tokens: int | None = None,
        embed_dim: int = 256,
        condition_dim: int | None = None,
        gate_mode: str = "dynamic",
        fusion_position: str = "post_encoder",
        in_backbone_num_heads: int = 8,
        in_backbone_dropout: float = 0.0,
        use_cross_scale_refiner: bool = True,
        in_backbone_fusion_type: str = "old_fusion",
        freeze_text: bool = False,
        text_train_layers: int | None = None,
        freeze_audio: bool = True,
        use_audio: bool = True,
        visual_token_grid: int = 2,
        visual_token_stages: tuple[int, ...] = (1, 2),
        visual_use_global_token: bool = True,
    ):
        super().__init__()
        if fusion_position not in {"post_encoder", "in_backbone"}:
            raise ValueError("fusion_position must be 'post_encoder' or 'in_backbone'.")
        self.fusion_position = fusion_position
        condition_dim = condition_dim or embed_dim
        self.image_encoder = EUPEConvNeXtB(
            eupe_weights,
            condition_dim=condition_dim,
            use_in_backbone_fusion=fusion_position == "in_backbone",
            condition_num_heads=in_backbone_num_heads,
            condition_dropout=in_backbone_dropout,
            use_cross_scale_refiner=use_cross_scale_refiner,
            in_backbone_fusion_type=in_backbone_fusion_type,
        )
        self.visual_token_encoder = VisualTokenEncoder(
            feature_dims=(256, 512, 1024),
            condition_dim=condition_dim,
            token_grid=visual_token_grid,
            local_stages=visual_token_stages,
            use_global_token=visual_use_global_token,
        )
        self.text_encoder = TextTokenEncoder(
            text_model_path,
            out_dim=condition_dim,
            freeze=freeze_text,
            train_layers=text_train_layers,
        )
        self.audio_encoder = None
        if use_audio and audio_model_path:
            audio_encoder_type = audio_encoder_type.lower()
            if audio_encoder_type in ("hubert", "hubert_base", "hubert-base"):
                self.audio_encoder = HubertAudioTokenEncoder(
                    audio_model_path,
                    out_dim=condition_dim,
                    num_tokens=audio_num_tokens,
                    freeze=freeze_audio,
                    encoder_dtype=audio_encoder_dtype or "float32",
                    keep_sequence=audio_keep_sequence,
                    max_sequence_tokens=audio_max_condition_tokens,
                )
            else:
                raise ValueError("This reproducibility package only supports HuBERT-Base.")
        self.fusion = ModalityTokenFusion(embed_dim=condition_dim, mode=gate_mode)
        self.cross_attn = TargetConditionCrossAttention(condition_dim=condition_dim)
        if fusion_position == "in_backbone":
            for parameter in self.cross_attn.parameters():
                parameter.requires_grad = False
        self.decoder = SegmentationDecoder(c4_dims=1024, factor=2, num_classes=2)

    def forward(
        self,
        image: torch.Tensor,
        input_ids: torch.Tensor | None = None,
        attention_mask: torch.Tensor | None = None,
        audio_path=None,
        visual_prompt_image: torch.Tensor | None = None,
        visual_prompt_bbox: torch.Tensor | None = None,
        visual_prompt_valid: torch.Tensor | None = None,
        visual_prompt_mask: torch.Tensor | None = None,
        visual_prompt_scribble: torch.Tensor | None = None,
        modality: str = "omni",
        detach_condition_tokens: bool = False,
    ):
        input_shape = image.shape[-2:]

        text_tokens = text_mask = None
        audio_tokens = audio_mask = None
        visual_tokens = visual_mask = None

        if modality in ("text", "text_audio", "audio_text", "omni"):
            text_tokens, text_mask = self.text_encoder(input_ids, attention_mask)
        if modality in ("audio", "text_audio", "audio_text", "omni") and self.audio_encoder is not None:
            audio_tokens, audio_mask = self.audio_encoder(audio_path=audio_path, batch_size=image.shape[0], device=image.device)
        if modality in ("visual", "omni") and visual_prompt_image is not None and visual_prompt_mask is not None:
            support_features = self.image_encoder(visual_prompt_image)
            visual_tokens, visual_mask = self.visual_token_encoder(
                support_features,
                visual_prompt_mask,
                visual_prompt_valid,
            )

        # GDL main branch: fused Omni loss cannot overwrite modality encoders.
        # They are instead optimized by the unimodal auxiliary losses.
        if detach_condition_tokens:
            text_tokens = text_tokens.detach() if text_tokens is not None else None
            audio_tokens = audio_tokens.detach() if audio_tokens is not None else None
            visual_tokens = visual_tokens.detach() if visual_tokens is not None else None

        if self.fusion_position == "in_backbone":
            if text_tokens is None and audio_tokens is None and visual_tokens is None:
                fused_features = self.image_encoder(image)
                gate_weights = None
                condition_mask = None
            elif self.fusion.mode == "dynamic":
                prepared = self.fusion.prepare_modalities(
                    text=text_tokens,
                    audio=audio_tokens,
                    visual=visual_tokens,
                    text_mask=text_mask,
                    audio_mask=audio_mask,
                    visual_mask=visual_mask,
                )
                gate_weights = self.fusion.compute_weights(prepared)
                fused_features = self.image_encoder(
                    image,
                    modality_tokens=prepared["tokens"],
                    modality_masks=prepared["masks"],
                    modality_weights=gate_weights,
                )
                condition_mask = None
            else:
                condition_tokens, condition_mask, gate_weights = self.fusion(
                    text=text_tokens,
                    audio=audio_tokens,
                    visual=visual_tokens,
                    text_mask=text_mask,
                    audio_mask=audio_mask,
                    visual_mask=visual_mask,
                )
                fused_features = self.image_encoder(
                    image,
                    condition_tokens=condition_tokens,
                    condition_mask=condition_mask,
                )
        else:
            target_features = self.image_encoder(image)
            if text_tokens is None and audio_tokens is None and visual_tokens is None:
                fused_features = target_features
                gate_weights = None
                condition_mask = None
            elif self.fusion.mode == "dynamic":
                prepared = self.fusion.prepare_modalities(
                    text=text_tokens,
                    audio=audio_tokens,
                    visual=visual_tokens,
                    text_mask=text_mask,
                    audio_mask=audio_mask,
                    visual_mask=visual_mask,
                )
                gate_weights = self.fusion.compute_weights(prepared)
                fused_features = self.cross_attn.forward_modalities(
                    target_features,
                    prepared["tokens"],
                    prepared["masks"],
                    gate_weights,
                )
                condition_mask = None
            else:
                condition_tokens, condition_mask, gate_weights = self.fusion(
                    text=text_tokens,
                    audio=audio_tokens,
                    visual=visual_tokens,
                    text_mask=text_mask,
                    audio_mask=audio_mask,
                    visual_mask=visual_mask,
                )
                fused_features = self.cross_attn(target_features, condition_tokens, condition_mask)

        logits = self.decoder(fused_features[3], fused_features[2], fused_features[1], fused_features[0])
        logits = F.interpolate(logits, size=input_shape, mode="bilinear", align_corners=True)
        return {"logits": logits, "gate_weights": gate_weights, "condition_mask": condition_mask}
