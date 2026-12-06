from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from omnirseg.config import load_config
from eval import build_eval_loader
from train import build_model, load_model_checkpoint, move_batch, seed_everything

COMBINATIONS = {"T": {"text"}, "V": {"visual"}, "A": {"audio"},
    "T+V": {"text", "visual"}, "T+A": {"text", "audio"},
    "A+V": {"audio", "visual"}, "T+A+V": {"text", "audio", "visual"}}

def prepare(config, checkpoint, device):
    cfg = load_config(config)
    seed_everything(cfg["train"].get("seed", 3407))
    model = build_model(cfg, cfg["model"]["gate_mode"]).to(device)
    load_model_checkpoint(model, checkpoint, device=device, modality="omni")
    model.eval().requires_grad_(False)
    return cfg, model

def common_loader(cfg, split, batch_size, workers, audio_source):
    spec = {"split_mode": "visual", "modality": "omni",
            "include_visual_prompt": True, "use_visual_reference_bank": True}
    return build_eval_loader(cfg, spec, split, batch_size, workers, audio_source)

def forward_prompts(model, batch, combination):
    selected = COMBINATIONS[combination]
    kwargs = {"image": batch["image"], "modality": "omni"}
    for name in ["input_ids", "attention_mask"]:
        kwargs[name] = batch[name] if "text" in selected else None
    kwargs["audio_path"] = batch["audio_path"] if "audio" in selected else None
    for name in ["visual_prompt_image", "visual_prompt_mask", "visual_prompt_bbox",
                 "visual_prompt_valid", "visual_prompt_scribble"]:
        kwargs[name] = batch.get(name) if "visual" in selected else None
    return model(**kwargs)
