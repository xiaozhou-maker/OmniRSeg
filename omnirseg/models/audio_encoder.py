from __future__ import annotations

import os
import wave

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class HubertAudioTokenEncoder(nn.Module):
    def __init__(
        self,
        model_path: str,
        out_dim: int,
        num_tokens: int = 4,
        freeze: bool = True,
        target_sample_rate: int = 16000,
        encoder_dtype: str = "float32",
        local_files_only: bool = True,
        lazy_init: bool = True,
        keep_sequence: bool = False,
        max_sequence_tokens: int | None = None,
    ):
        super().__init__()
        self.model_path = model_path
        self.num_tokens = num_tokens
        self.keep_sequence = keep_sequence
        self.max_sequence_tokens = max_sequence_tokens
        self.freeze = freeze
        self.target_sample_rate = target_sample_rate
        self.encoder_dtype = encoder_dtype
        self.local_files_only = local_files_only
        self.encoder = None
        self.feature_extractor = None
        self.target_num_samples = (
            (max_sequence_tokens + 1) * 320
            if keep_sequence and max_sequence_tokens is not None
            else None
        )
        self.project = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, out_dim), nn.GELU(), nn.Linear(out_dim, out_dim))
        if not lazy_init:
            self._ensure_loaded(torch.device("cpu"))

    def _dtype(self, device):
        if device.type == "cpu":
            return torch.float32
        if self.encoder_dtype == "bfloat16":
            return torch.bfloat16
        if self.encoder_dtype == "float16":
            return torch.float16
        return torch.float32

    def _ensure_loaded(self, device):
        if self.encoder is not None:
            self.encoder.to(device=device, dtype=self._dtype(device))
            if self.freeze:
                self.encoder.eval()
            return
        from transformers import AutoFeatureExtractor, HubertModel

        self.feature_extractor = AutoFeatureExtractor.from_pretrained(
            self.model_path, local_files_only=self.local_files_only
        )
        self.encoder = HubertModel.from_pretrained(self.model_path, local_files_only=self.local_files_only)
        if self.freeze:
            self.encoder.eval()
            for param in self.encoder.parameters():
                param.requires_grad = False
        else:
            # ARES keeps every rank on the same HuBERT graph. Disabling
            # stochastic layer skipping is more robust than relying on rank RNGs.
            self.encoder.config.layerdrop = 0.0
        self.encoder.to(device=device, dtype=self._dtype(device))

    def forward(self, audio_path=None, batch_size: int | None = None, device=None):
        device = device or next(self.project.parameters()).device
        paths = self._normalize_paths(audio_path, batch_size)
        if not paths:
            return None, None
        self._ensure_loaded(device)
        waveforms = [self._resample(*self._read_wav(path)) for path in paths]
        inputs = self.feature_extractor(
            waveforms,
            sampling_rate=self.target_sample_rate,
            return_tensors="pt",
            padding="max_length" if self.target_num_samples is not None else True,
            truncation=self.target_num_samples is not None,
            max_length=self.target_num_samples,
            return_attention_mask=True,
        )
        input_values = inputs.input_values.to(device=device)
        attention_mask = inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device=device)
        with torch.no_grad() if self.freeze else torch.enable_grad():
            hidden = self.encoder(
                input_values=input_values,
                attention_mask=attention_mask,
                return_dict=True,
            ).last_hidden_state
        if attention_mask is not None:
            mask = self.encoder._get_feature_vector_attention_mask(hidden.shape[1], attention_mask).bool()
        else:
            mask = torch.ones(hidden.shape[:2], device=hidden.device, dtype=torch.bool)
        if self.keep_sequence:
            tokens, mask = self._limit_sequence(hidden, mask)
        else:
            tokens = F.adaptive_avg_pool1d(hidden.transpose(1, 2), self.num_tokens).transpose(1, 2)
            mask = torch.ones(tokens.shape[:2], device=tokens.device, dtype=torch.bool)
        tokens = self.project(tokens.to(dtype=self.project[0].weight.dtype))
        return tokens, mask

    def _limit_sequence(self, hidden, mask):
        if self.max_sequence_tokens is None or hidden.shape[1] <= self.max_sequence_tokens:
            return hidden, mask
        hidden = hidden[:, : self.max_sequence_tokens]
        mask = mask[:, : self.max_sequence_tokens]
        return hidden, mask

    def _normalize_paths(self, audio_path, batch_size):
        if audio_path is None:
            return []
        if isinstance(audio_path, (str, os.PathLike)):
            paths = [str(audio_path)]
        else:
            paths = [str(path) for path in audio_path if path]
        if batch_size is not None:
            paths = paths[:batch_size]
        return paths

    def _read_wav(self, path):
        with wave.open(path, "rb") as wav_file:
            sample_rate = wav_file.getframerate()
            channels = wav_file.getnchannels()
            sample_width = wav_file.getsampwidth()
            frames = wav_file.readframes(wav_file.getnframes())
        if sample_width != 2:
            raise ValueError(f"Only 16-bit PCM WAV is supported: {path}")
        waveform = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if channels > 1:
            waveform = waveform.reshape(-1, channels).mean(axis=1)
        return waveform, sample_rate

    def _resample(self, waveform, sample_rate):
        if sample_rate == self.target_sample_rate:
            return waveform.astype(np.float32)
        new_length = max(1, int(round(len(waveform) * self.target_sample_rate / sample_rate)))
        old_x = np.linspace(0.0, 1.0, num=len(waveform), endpoint=False)
        new_x = np.linspace(0.0, 1.0, num=new_length, endpoint=False)
        return np.interp(new_x, old_x, waveform).astype(np.float32)
