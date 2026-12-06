from __future__ import annotations

import copy
import json
import os
import pickle
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    import pycocotools.mask as mask_utils
except Exception as exc:  # pragma: no cover
    mask_utils = None
    _mask_import_error = exc


IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
VISUAL_PROMPT_TYPES = {"bbox", "mask", "scribble"}


class OmniRSegDataset(Dataset):
    """Reader for OmniRSeg-70K annotations and prompt files."""

    def __init__(
        self,
        data_root: str,
        refsfile: str | None = None,
        instancesfile: str | None = None,
        visual_reference_bank: str | None = None,
        split_indices_file: str | None = None,
        split: str = "train",
        split_mode: str = "omni_with_negative",
        image_size: int = 896,
        max_tokens: int = 50,
        tokenizer_path: str = "weights/gte-modernbert-base",
        audio_source: str = "random",
        mixed_audio_prob: float = 0.5,
        audio_noise_manifest: str | None = None,
        include_visual_prompt: bool = True,
        use_visual_reference_bank: bool = True,
        visual_prompt_types="all",
        visual_prompt_crop=None,
        modality: str | None = None,
        include_negative_samples: bool = True,
        deterministic_eval_text: bool = True,
    ):
        if split not in {"train", "val", "test"}:
            raise ValueError("split must be train, val, or test.")
        if split_mode not in {"text_audio", "visual", "omni", "omni_with_negative"}:
            raise ValueError("Unsupported split_mode.")
        if audio_source not in {"clean", "mixed", "random", "fixed_mixed"}:
            raise ValueError("audio_source must be clean, mixed, random, or fixed_mixed.")
        from transformers import AutoTokenizer

        self.data_root = Path(data_root)
        self.audio_clean_root = self.data_root / "Design_Audio"
        self.audio_mixed_root = self.data_root / "Mixed_Audio"
        self.refsfile = Path(refsfile or self.data_root / "omnirseg" / "refs(unc)_omni.p")
        self.instancesfile = Path(instancesfile or self.data_root / "omnirseg" / "instances.json")
        self.img_root = self.data_root / "images" / self.refsfile.parent.name / "JPEGImages"
        self.visual_reference_bank = Path(visual_reference_bank or self.data_root / "visual_reference_bank.json")
        self.split_indices_file = Path(split_indices_file or self.data_root / "split_indices_visual_prompt.json")
        self.split = split
        self.split_mode = split_mode
        self.image_size = image_size
        self.max_tokens = max_tokens
        self.audio_source = audio_source
        self.mixed_audio_prob = mixed_audio_prob
        self.audio_noise_manifest = Path(audio_noise_manifest) if audio_noise_manifest else None
        self.fixed_noisy_ids = self._load_fixed_noisy_ids()
        self.include_visual_prompt = include_visual_prompt
        self.use_visual_reference_bank = use_visual_reference_bank
        self.visual_prompt_types = self._normalize_visual_prompt_types(visual_prompt_types)
        self.visual_prompt_crop = self._normalize_visual_prompt_crop(visual_prompt_crop)
        self.modality = modality or self._infer_modality_from_split_mode(split_mode)
        self.include_negative_samples = include_negative_samples
        self.deterministic_eval_text = deterministic_eval_text
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        self.samples = self._load_samples()

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        image_path = self.img_root / sample["file_name"]
        image, _, _ = self._load_image_tensor(image_path)
        mask = self._target_mask(sample)
        expressions = sample["expressions"]["raw"]
        if self.split != "train" and self.deterministic_eval_text:
            text = expressions[0]
        else:
            text = random.choice(expressions)
        encoded = self.tokenizer(
            text,
            max_length=self.max_tokens,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        visual = self._load_visual_prompt(sample)
        audio_path = self._select_audio(sample)
        return {
            "image": image,
            "mask": mask.long(),
            "input_ids": encoded["input_ids"].squeeze(0).long(),
            "attention_mask": encoded["attention_mask"].squeeze(0).long(),
            "audio_path": audio_path or "",
            "visual_prompt_image": visual["image"],
            "visual_prompt_bbox": visual["bbox"],
            "visual_prompt_valid": visual["valid"],
            "visual_prompt_mask": visual["mask"],
            "visual_prompt_scribble": visual["scribble"],
            # GDL uses this to restrict the visual auxiliary objective to the
            # human-curated visual-only-valid subset. Omni samples themselves
            # are deliberately not filtered by this flag.
            "visual_only_ok": torch.tensor(bool(sample.get("visual_only_ok", False)), dtype=torch.bool),
            "meta": {
                "file_name": sample["file_name"],
                "expression": text,
                "sample_id": sample.get("sample_id"),
                "empty": sample["annotations"][0].get("empty", False),
            },
        }

    @staticmethod
    def _key(value):
        return str(value)

    @staticmethod
    def _normalize_visual_prompt_types(value):
        if value is None:
            return set(VISUAL_PROMPT_TYPES)
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"all", "*"}:
                return set(VISUAL_PROMPT_TYPES)
            if text in {"none", "null", "false", "off"}:
                return set()
            values = [item.strip().lower() for item in text.replace("+", ",").split(",") if item.strip()]
        else:
            values = [str(item).strip().lower() for item in value]
        unknown = sorted(set(values) - VISUAL_PROMPT_TYPES)
        if unknown:
            raise ValueError(f"Unknown visual_prompt_types: {unknown}. Choose from bbox, mask, scribble, all, none.")
        return set(values)

    @staticmethod
    def _normalize_visual_prompt_crop(value):
        default = {
            "visual": False,
            "omni": False,
            "margin_ratio": 0.25,
            "square": True,
            "min_size": 32,
            "source": "mask",
        }
        if value is None:
            return default
        if isinstance(value, bool):
            out = dict(default)
            out["visual"] = value
            out["omni"] = value
            return out
        if not isinstance(value, dict):
            raise ValueError("visual_prompt_crop must be a bool or mapping.")
        out = dict(default)
        out.update(value)
        out["visual"] = bool(out.get("visual", False))
        out["omni"] = bool(out.get("omni", False))
        out["margin_ratio"] = float(out.get("margin_ratio", 0.25))
        out["square"] = bool(out.get("square", True))
        out["min_size"] = int(out.get("min_size", 32))
        out["source"] = str(out.get("source", "mask")).lower()
        if out["source"] not in {"mask", "bbox"}:
            raise ValueError("visual_prompt_crop.source must be 'mask' or 'bbox'.")
        return out

    @staticmethod
    def _infer_modality_from_split_mode(split_mode):
        if split_mode == "visual":
            return "visual"
        if split_mode in {"omni", "omni_with_negative"}:
            return "omni"
        return "text_audio"

    def _load_samples(self):
        with open(self.instancesfile, "r") as f:
            instances = json.load(f)
        ann_by_id = {self._key(ann["id"]): ann for ann in instances.get("annotations", [])}
        image_by_id = {self._key(img["id"]): img for img in instances.get("images", [])}
        split_ids = self._load_split_ids()
        visual_bank = self._load_visual_bank()
        with open(self.refsfile, "rb") as f:
            refs = pickle.load(f)

        samples = []
        for ref in refs:
            if ref.get("split") != self.split:
                continue
            # This curated subset is used only for visual-only training/evaluation.
            # Omni mode uses every sample's visual_prompt_id.
            if self.split_mode == "visual" and not ref.get("visual_only_ok", False):
                continue
            sample_id = self._key(ref.get("sample_id", ref.get("ann_id", ref.get("ref_id"))))
            ann_id = ref.get("ann_id", ref.get("ref_id", sample_id))
            instance_ann = ann_by_id.get(self._key(ann_id))
            if instance_ann is None or not self._keep_sample(sample_id, instance_ann, split_ids):
                continue
            image_id = ref.get("image_id", instance_ann.get("image_id"))
            image_info = image_by_id.get(self._key(image_id), {})
            file_name = self._basename(ref.get("file_name") or image_info.get("file_name"))
            expressions = self._load_ref_expressions(ref)
            if file_name is None or not expressions:
                continue
            sample = {
                "image_id": image_id,
                "file_name": file_name,
                "width": image_info.get("width"),
                "height": image_info.get("height"),
                "expressions": {"raw": expressions},
                "annotations": [self._build_annotation(instance_ann, ann_id)],
                "sample_id": sample_id,
                "ann_id": ann_id,
                "audio": self._build_audio(ref.get("audio", {}), sample_id),
                "match_key": ref.get("match_key"),
                "visual_only_ok": bool(ref.get("visual_only_ok", False)),
            }
            if self.include_visual_prompt:
                sample["visual_prompt"] = self._build_visual_prompt(ref, visual_bank, ann_by_id, image_by_id, sample_id)
            samples.append(sample)
        return samples

    def _load_fixed_noisy_ids(self):
        if self.audio_source != "fixed_mixed":
            return set()
        if self.audio_noise_manifest is None or not self.audio_noise_manifest.exists():
            raise FileNotFoundError("fixed_mixed audio requires an audio_noise_manifest.")
        with open(self.audio_noise_manifest, "r") as f:
            manifest = json.load(f)
        if manifest.get("mode") != "fixed_mixed_audio":
            raise ValueError(f"Unsupported audio noise manifest mode: {manifest.get('mode')}")
        ids = manifest.get("splits", {}).get(self.split, [])
        return {self._key(item) for item in ids}

    def _load_split_ids(self):
        if not self.split_indices_file.exists():
            return None
        with open(self.split_indices_file, "r") as f:
            split_indices = json.load(f)
        if self.split_mode == "omni_with_negative":
            split_cfg = split_indices.get(self.split, {})
            return {
                "omni": {self._key(item) for item in split_cfg.get("omni", [])},
                "text_audio": {self._key(item) for item in split_cfg.get("text_audio", [])},
            }
        ids = split_indices.get(self.split, {}).get(self.split_mode)
        return {self._key(item) for item in ids} if ids is not None else None

    def _keep_sample(self, sample_id, ann, split_ids):
        is_empty = self._is_empty_annotation(ann)
        if is_empty and not self.include_negative_samples:
            return False
        if split_ids is None:
            return True
        if self.split_mode != "omni_with_negative":
            return sample_id in split_ids
        return sample_id in split_ids["omni"] or (sample_id in split_ids["text_audio"] and is_empty)

    def _load_visual_bank(self):
        if not self.use_visual_reference_bank or not self.visual_reference_bank.exists():
            return {}
        with open(self.visual_reference_bank, "r") as f:
            return json.load(f).get("bank", {})

    def _load_ref_expressions(self, ref):
        out = []
        for sentence in ref.get("sentences", []):
            text = sentence.get("raw", sentence.get("sent"))
            if text:
                out.append(text)
        return out

    def _build_annotation(self, instance_ann, ann_id):
        empty = self._is_empty_annotation(instance_ann)
        return {
            "id": -1 if empty else ann_id,
            "bbox": instance_ann.get("bbox") or [0, 0, 0, 0],
            "segmentation": [] if empty else instance_ann.get("segmentation"),
            "scribble_segmentation": [] if empty else instance_ann.get("scribble_segmentation"),
            "empty": empty,
        }

    def _is_empty_annotation(self, ann):
        bbox = ann.get("bbox") or [0, 0, 0, 0]
        return len(bbox) < 4 or bbox[2] <= 0 or bbox[3] <= 0 or ann.get("area", 0) <= 0

    def _build_audio(self, audio_info, sample_id):
        clean = audio_info.get("clean")
        mixed = audio_info.get("mixed")
        file_name = audio_info.get("file_name") or self._basename(clean) or f"{sample_id}.wav"
        return {
            "clean": self._resolve_current_root(clean or file_name, self.audio_clean_root),
            "mixed": self._resolve_current_root(mixed or file_name, self.audio_mixed_root),
            "file_name": self._basename(file_name),
        }

    def _build_visual_prompt(self, ref, visual_bank, ann_by_id, image_by_id, sample_id):
        prompt_ann = ann_by_id.get(self._key(ref.get("visual_prompt_id")))
        if prompt_ann is not None:
            prompt_image = image_by_id.get(self._key(prompt_ann.get("image_id")), {})
            file_name = self._basename(prompt_image.get("file_name"))
            if file_name:
                return {
                    "enabled": True,
                    "file_name": file_name,
                    "bbox": prompt_ann.get("bbox", [0, 0, 0, 0]),
                    "segmentation": prompt_ann.get("segmentation"),
                    "scribble_segmentation": prompt_ann.get("scribble_segmentation"),
                }
        prompt = copy.deepcopy(ref.get("visual_prompt", {}))
        enabled = prompt.get("enabled", False)
        candidate = prompt.get("reference") or prompt.get("candidate") or {}
        if self.use_visual_reference_bank and not self._has_visual_candidate_identity(candidate):
            candidate = self._select_visual_candidate(ref, visual_bank, sample_id, prompt) or candidate
            enabled = enabled or self._has_visual_candidate_identity(candidate)
        if not enabled or not self._has_visual_candidate_identity(candidate):
            return {"enabled": False}
        candidate = candidate or prompt
        ann_id = candidate.get("ann_id", candidate.get("sample_id"))
        image_id = candidate.get("image_id", ann_id)
        prompt_ann = ann_by_id.get(self._key(ann_id), {})
        prompt_image = image_by_id.get(self._key(image_id), {})
        return {
            "enabled": True,
            "file_name": self._basename(candidate.get("image_path") or prompt_image.get("file_name")),
            "bbox": candidate.get("bbox", prompt_ann.get("bbox", [0, 0, 0, 0])),
            "segmentation": prompt_ann.get("segmentation"),
            "scribble_segmentation": prompt_ann.get("scribble_segmentation"),
        }

    def _has_visual_candidate_identity(self, candidate):
        return bool(candidate and (candidate.get("ann_id") or candidate.get("sample_id") or candidate.get("image_path") or candidate.get("file_name")))

    def _select_visual_candidate(self, ref, visual_bank, sample_id, prompt):
        candidates = visual_bank.get(self.split, {}).get(ref.get("match_key") or prompt.get("match_key"), [])
        for candidate in candidates:
            if self._key(candidate.get("sample_id")) != sample_id:
                return candidate
        return None

    def _target_mask(self, sample):
        ann = sample["annotations"][0]
        if ann.get("empty", False):
            return torch.zeros((self.image_size, self.image_size), dtype=torch.long)
        mask = self._segmentation_to_mask(ann.get("segmentation"), sample.get("height"), sample.get("width"))
        return self._resize_mask(mask)

    def _load_visual_prompt(self, sample):
        prompt = sample.get("visual_prompt", {})
        if not prompt.get("enabled") or not prompt.get("file_name"):
            zeros = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
            return {
                "image": torch.zeros((3, self.image_size, self.image_size), dtype=torch.float32),
                "bbox": torch.zeros(4, dtype=torch.float32),
                "valid": torch.tensor(0, dtype=torch.long),
                "mask": zeros,
                "scribble": zeros.clone(),
            }
        path = self.img_root / prompt["file_name"]
        pil_image = Image.open(path).convert("RGB")
        width, height = pil_image.size
        bbox_xywh = prompt.get("bbox", [0, 0, 0, 0])
        full_mask = self._segmentation_to_mask(prompt.get("segmentation"), height, width)
        full_scribble = self._segmentation_to_mask(prompt.get("scribble_segmentation"), height, width)

        if self._should_crop_visual_prompt():
            crop_box = self._visual_prompt_crop_box(full_mask, bbox_xywh, width, height)
            pil_image, full_mask, full_scribble, bbox_xyxy = self._crop_visual_prompt_inputs(
                pil_image, full_mask, full_scribble, bbox_xywh, crop_box
            )
            crop_width, crop_height = pil_image.size
            scale_x = self.image_size / max(crop_width, 1)
            scale_y = self.image_size / max(crop_height, 1)
            image = self._pil_to_tensor(pil_image)
            scaled_bbox = [bbox_xyxy[0] * scale_x, bbox_xyxy[1] * scale_y, bbox_xyxy[2] * scale_x, bbox_xyxy[3] * scale_y]
        else:
            scale_x = self.image_size / max(width, 1)
            scale_y = self.image_size / max(height, 1)
            image = self._pil_to_tensor(pil_image)
            scaled_bbox = self._bbox_xywh_to_xyxy(bbox_xywh, scale_x, scale_y)

        if "bbox" in self.visual_prompt_types:
            bbox = torch.tensor(scaled_bbox, dtype=torch.float32)
        else:
            bbox = torch.zeros(4, dtype=torch.float32)
        if "mask" in self.visual_prompt_types:
            mask = self._resize_mask(full_mask).float().unsqueeze(0)
        else:
            mask = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        if "scribble" in self.visual_prompt_types:
            scribble = self._resize_mask(full_scribble).float().unsqueeze(0)
        else:
            scribble = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)
        return {"image": image, "bbox": bbox, "valid": torch.tensor(1, dtype=torch.long), "mask": mask, "scribble": scribble}

    def _should_crop_visual_prompt(self):
        modality = str(self.modality or "").lower()
        if modality == "visual":
            return bool(self.visual_prompt_crop.get("visual", False))
        if modality == "omni":
            return bool(self.visual_prompt_crop.get("omni", False))
        return False

    def _visual_prompt_crop_box(self, mask, bbox_xywh, width, height):
        source = self.visual_prompt_crop.get("source", "mask")
        if source == "mask":
            box = self._mask_bbox(mask)
            if box is None:
                box = self._bbox_xywh_to_xyxy_unscaled(bbox_xywh)
        else:
            box = self._bbox_xywh_to_xyxy_unscaled(bbox_xywh)
            if box is None:
                box = self._mask_bbox(mask)
        if box is None:
            return (0, 0, width, height)
        x1, y1, x2, y2 = box
        crop_w = max(1.0, x2 - x1)
        crop_h = max(1.0, y2 - y1)
        min_size = max(1.0, float(self.visual_prompt_crop.get("min_size", 32)))
        crop_w = max(crop_w, min_size)
        crop_h = max(crop_h, min_size)
        if self.visual_prompt_crop.get("square", True):
            side = max(crop_w, crop_h)
            crop_w = side
            crop_h = side
        margin = max(0.0, float(self.visual_prompt_crop.get("margin_ratio", 0.25)))
        crop_w *= 1.0 + 2.0 * margin
        crop_h *= 1.0 + 2.0 * margin
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        left = int(np.floor(cx - crop_w * 0.5))
        top = int(np.floor(cy - crop_h * 0.5))
        right = int(np.ceil(cx + crop_w * 0.5))
        bottom = int(np.ceil(cy + crop_h * 0.5))
        left, right = self._clip_span(left, right, width)
        top, bottom = self._clip_span(top, bottom, height)
        return (left, top, right, bottom)

    def _crop_visual_prompt_inputs(self, image, mask, scribble, bbox_xywh, crop_box):
        left, top, right, bottom = crop_box
        cropped_image = image.crop((left, top, right, bottom))
        cropped_mask = mask[top:bottom, left:right]
        cropped_scribble = scribble[top:bottom, left:right]
        bbox_xyxy = self._bbox_xywh_to_xyxy_unscaled(bbox_xywh) or [0.0, 0.0, 0.0, 0.0]
        x1 = min(max(bbox_xyxy[0] - left, 0.0), max(right - left, 0))
        y1 = min(max(bbox_xyxy[1] - top, 0.0), max(bottom - top, 0))
        x2 = min(max(bbox_xyxy[2] - left, 0.0), max(right - left, 0))
        y2 = min(max(bbox_xyxy[3] - top, 0.0), max(bottom - top, 0))
        return cropped_image, cropped_mask, cropped_scribble, [x1, y1, x2, y2]

    def _mask_bbox(self, mask):
        ys, xs = np.where(mask > 0)
        if len(xs) == 0 or len(ys) == 0:
            return None
        return [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]

    def _bbox_xywh_to_xyxy_unscaled(self, bbox):
        if bbox is None or len(bbox) < 4:
            return None
        x, y, w, h = [float(v) for v in bbox]
        if w <= 0 or h <= 0:
            return None
        return [x, y, x + w, y + h]

    def _clip_span(self, start, end, limit):
        limit = int(limit)
        size = max(1, int(end) - int(start))
        if size >= limit:
            return 0, limit
        start = max(0, min(int(start), limit - size))
        end = start + size
        return start, end

    def _select_audio(self, sample):
        source = self.audio_source
        if source == "random":
            source = "mixed" if random.random() < self.mixed_audio_prob else "clean"
        elif source == "fixed_mixed":
            source = "mixed" if self._key(sample.get("sample_id")) in self.fixed_noisy_ids else "clean"
        path = sample.get("audio", {}).get(source) or sample.get("audio", {}).get("clean") or sample.get("audio", {}).get("mixed")
        return path if path and os.path.exists(path) else ""

    def _load_image_tensor(self, path):
        image = Image.open(path).convert("RGB")
        old_w, old_h = image.size
        return self._pil_to_tensor(image), self.image_size / max(old_w, 1), self.image_size / max(old_h, 1)

    def _pil_to_tensor(self, image):
        image = image.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float() / 255.0
        return (arr - IMAGENET_MEAN) / IMAGENET_STD

    def _image_size(self, path):
        with Image.open(path) as image:
            width, height = image.size
        return height, width

    def _resize_mask(self, mask):
        image = Image.fromarray(mask.astype(np.uint8) * 255)
        image = image.resize((self.image_size, self.image_size), Image.NEAREST)
        return torch.from_numpy((np.asarray(image) > 127).astype(np.int64))

    def _segmentation_to_mask(self, segmentation, height, width):
        if mask_utils is None:
            raise ImportError("pycocotools is required to decode OmniRef masks.") from _mask_import_error
        height = int(height or self.image_size)
        width = int(width or self.image_size)
        if segmentation is None or segmentation == []:
            return np.zeros((height, width), dtype=np.uint8)
        if isinstance(segmentation, dict):
            rle = segmentation
        elif isinstance(segmentation, list):
            if len(segmentation) == 0:
                return np.zeros((height, width), dtype=np.uint8)
            if all(isinstance(item, dict) for item in segmentation):
                rle = mask_utils.merge(segmentation)
            else:
                rle = mask_utils.merge(mask_utils.frPyObjects(segmentation, height, width))
        else:
            raise TypeError(f"Unsupported segmentation type: {type(segmentation)}")
        mask = mask_utils.decode(rle)
        if mask.ndim == 3:
            mask = np.any(mask, axis=2)
        return mask.astype(np.uint8)

    def _bbox_xywh_to_xyxy(self, bbox, scale_x, scale_y):
        x, y, w, h = [float(v) for v in bbox]
        return [x * scale_x, y * scale_y, (x + w) * scale_x, (y + h) * scale_y]

    def _basename(self, path):
        return os.path.basename(path) if path else None

    def _resolve_current_root(self, path, root):
        file_name = self._basename(path)
        return str(root / file_name) if file_name else None


def collate_omniref(batch):
    keys = [
        "image",
        "mask",
        "input_ids",
        "attention_mask",
        "visual_prompt_image",
        "visual_prompt_bbox",
        "visual_prompt_valid",
        "visual_prompt_mask",
        "visual_prompt_scribble",
        "visual_only_ok",
    ]
    out = {key: torch.stack([item[key] for item in batch], dim=0) for key in keys}
    out["audio_path"] = [item["audio_path"] for item in batch]
    out["meta"] = [item["meta"] for item in batch]
    return out


def build_dataloader(dataset: Dataset, batch_size: int, workers: int = 4, shuffle: bool = True, sampler=None):
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle if sampler is None else False,
        sampler=sampler,
        num_workers=workers,
        pin_memory=True,
        collate_fn=collate_omniref,
        drop_last=False,
    )
