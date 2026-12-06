from __future__ import annotations

import torch
from torch import nn


def _get_nested_attr(module: nn.Module, path: str):
    current = module
    for item in path.split("."):
        if not hasattr(current, item):
            return None
        current = getattr(current, item)
    return current


def _as_layer_list(layers) -> list[nn.Module]:
    if isinstance(layers, nn.ModuleList):
        return list(layers)
    if isinstance(layers, (list, tuple)) and all(isinstance(layer, nn.Module) for layer in layers):
        return list(layers)
    return []


def get_text_encoder_layers(text_encoder: nn.Module) -> list[nn.Module]:
    for path in (
        "encoder.layer",
        "encoder.layers",
        "layers",
        "model.layers",
        "transformer.layer",
        "transformer.h",
    ):
        layers = _as_layer_list(_get_nested_attr(text_encoder, path))
        if layers:
            return layers
    raise AttributeError(
        f"Could not locate transformer layers in {text_encoder.__class__.__name__}; "
        "expected one of encoder.layer, encoder.layers, layers, model.layers, transformer.layer, or transformer.h."
    )


class TextTokenEncoder(nn.Module):
    def __init__(
        self,
        model_path: str,
        out_dim: int,
        freeze: bool = False,
        train_layers: int | None = None,
        local_files_only: bool = True,
    ):
        super().__init__()
        from transformers import AutoModel

        self.encoder = AutoModel.from_pretrained(model_path, local_files_only=local_files_only).float()
        hidden_size = getattr(self.encoder.config, "hidden_size", None)
        if hidden_size is None:
            raise ValueError("Text encoder config has no hidden_size.")
        self.project = nn.Sequential(nn.LayerNorm(hidden_size), nn.Linear(hidden_size, out_dim))
        self.freeze = freeze
        self.train_layers = train_layers
        self._configure_trainable_layers()

    def _configure_trainable_layers(self):
        if self.freeze:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
            return
        if self.train_layers is None:
            for param in self.encoder.parameters():
                param.requires_grad = True
            return

        layers = get_text_encoder_layers(self.encoder)
        train_count = min(max(int(self.train_layers), 0), len(layers))
        for param in self.encoder.parameters():
            param.requires_grad = False
        for layer in layers[:train_count]:
            for param in layer.parameters():
                param.requires_grad = True

    def forward(self, input_ids: torch.Tensor | None, attention_mask: torch.Tensor | None):
        if input_ids is None or attention_mask is None:
            return None, None
        if self.freeze:
            self.encoder.eval()
        with torch.no_grad() if self.freeze else torch.enable_grad():
            hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask, return_dict=True).last_hidden_state
        return self.project(hidden), attention_mask.bool()
