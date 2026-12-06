from __future__ import annotations

import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Sampler
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

try:
    import swanlab
except Exception:
    swanlab = None

from omnirseg.config import load_config
from omnirseg.data import OmniRSegDataset, build_dataloader
from omnirseg.losses import segmentation_loss, segmentation_loss_per_sample
from omnirseg.metrics import mask_metric_sums
from omnirseg.model import OmniRSegModel


PROJECT_ROOT = Path(__file__).resolve().parent
SWANLAB_PROJECT = "Omni-Seg"


def resolve_project_path(path):
    if path is None:
        return None
    path = Path(path)
    return str(path if path.is_absolute() else PROJECT_ROOT / path)


def seed_everything(seed: int) -> None:
    """Match remotesam's reproducibility controls for every DDP rank."""
    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def parse_args():
    parser = argparse.ArgumentParser(description="Train OmniRSegModel.")
    parser.add_argument("--config", default="configs/omnirseg.yaml")
    parser.add_argument("--gate-mode", choices=["concat", "dynamic"], default=None)
    parser.add_argument("--modality", choices=["text", "audio", "visual", "text_audio", "audio_text", "omni"], default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--backbone-lr", type=float, default=None)
    parser.add_argument("--fusion-lr", type=float, default=None)
    parser.add_argument("--decoder-lr", type=float, default=None)
    parser.add_argument("--text-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None, help="Global Python/NumPy/PyTorch seed.")
    parser.add_argument("--train-audio-noise-ratio", type=int, choices=[0, 25, 50, 75, 100], default=None)
    parser.add_argument("--val-audio-noise-ratio", type=int, choices=[0, 25, 50, 75, 100], default=None)
    parser.add_argument("--test-audio-noise-ratio", type=int, choices=[0, 25, 50, 75, 100], default=None)
    amp_group = parser.add_mutually_exclusive_group()
    amp_group.add_argument("--amp", dest="amp", action="store_true")
    amp_group.add_argument("--no-amp", dest="amp", action="store_false")
    parser.set_defaults(amp=None)
    dgl_group = parser.add_mutually_exclusive_group()
    dgl_group.add_argument("--dgl", dest="dgl", action="store_true", help="Enable DGL for omni training.")
    dgl_group.add_argument("--no-dgl", dest="dgl", action="store_false", help="Disable DGL and run the baseline objective.")
    parser.set_defaults(dgl=None)
    parser.add_argument("--dgl-warmup-epochs", type=int, default=None, help="Override DGL warmup epochs.")
    parser.add_argument("--dgl-alpha", type=float, default=None, help="Set text/audio/visual DGL auxiliary weights together.")
    parser.add_argument("--checkpoint", default=None, help="Load model weights only (fine-tuning or --eval-only); optimizer/epoch are not restored.")
    parser.add_argument(
        "--resume",
        default=None,
        help="Resume training from a full checkpoint (model, optimizer, scheduler, epoch and best metric).",
    )
    parser.add_argument("--experiment-name", default=None, help="SwanLab experiment name. Overrides config swanlab.experiment_name.")
    parser.add_argument("--swanlab-project", default=None, help="SwanLab project name. Overrides config swanlab.project.")
    parser.add_argument("--disable-swanlab", action="store_true", help="Disable SwanLab logging for this run.")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--local-rank", type=int, default=None, help="Compatibility argument; torchrun uses LOCAL_RANK.")
    args = parser.parse_args()
    if args.checkpoint and args.resume:
        parser.error("--checkpoint and --resume are mutually exclusive")
    if args.eval_only and args.resume:
        parser.error("Use --checkpoint, not --resume, together with --eval-only")
    return args


def apply_train_overrides(cfg, args):
    train_cfg = cfg.setdefault("train", {})
    overrides = {
        "output_dir": args.output_dir,
        "batch_size": args.batch_size,
        "workers": args.workers,
        "epochs": args.epochs,
        "lr": args.lr,
        "backbone_lr": args.backbone_lr,
        "fusion_lr": args.fusion_lr,
        "decoder_lr": args.decoder_lr,
        "text_lr": args.text_lr,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "amp": args.amp,
    }
    for key, value in overrides.items():
        if value is not None:
            train_cfg[key] = value
    data_cfg = cfg.setdefault("data", {})
    ratio_overrides = {
        "train_audio_noise_ratio": args.train_audio_noise_ratio,
        "val_audio_noise_ratio": args.val_audio_noise_ratio,
        "test_audio_noise_ratio": args.test_audio_noise_ratio,
    }
    for key, value in ratio_overrides.items():
        if value is not None:
            data_cfg[key] = value
    if args.dgl is not None:
        cfg.setdefault("gdl", {})["enable"] = bool(args.dgl)
    gdl_cfg = cfg.setdefault("gdl", {})
    if args.dgl_warmup_epochs is not None:
        if args.dgl_warmup_epochs < 0:
            raise ValueError("--dgl-warmup-epochs must be non-negative.")
        gdl_cfg["warmup_epochs"] = args.dgl_warmup_epochs
    if args.dgl_alpha is not None:
        if args.dgl_alpha < 0:
            raise ValueError("--dgl-alpha must be non-negative.")
        for modality_name in ("text", "audio", "visual"):
            gdl_cfg[f"alpha_{modality_name}"] = args.dgl_alpha


def distributed_enabled():
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed(args):
    if not distributed_enabled():
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return False, 0, 1, 0, device
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed training requires CUDA with the nccl backend.")
    local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank if args.local_rank is not None else 0))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    return True, rank, world_size, local_rank, torch.device("cuda", local_rank)


def cleanup_distributed(is_distributed, local_rank=0):
    if is_distributed and dist.is_initialized():
        dist.barrier(device_ids=[local_rank])
        dist.destroy_process_group()


def is_main_process(rank=0):
    return rank == 0


def unwrap_model(model):
    return model.module if isinstance(model, DistributedDataParallel) else model


def move_batch(batch, device):
    tensor_keys = [key for key, value in batch.items() if torch.is_tensor(value)]
    for key in tensor_keys:
        batch[key] = batch[key].to(device, non_blocking=True)
    return batch


def build_model(cfg, gate_mode):
    model_cfg = cfg["model"]
    audio_encoder_type = model_cfg.get("audio_encoder_type", "hubert")
    if audio_encoder_type.lower() not in ("hubert", "hubert_base", "hubert-base"):
        raise ValueError("This reproducibility package only supports the HuBERT-Base audio encoder.")
    audio_model_path = model_cfg.get("hubert_model_path")
    model = OmniRSegModel(
        eupe_weights=resolve_project_path(model_cfg["eupe_weights"]),
        text_model_path=resolve_project_path(model_cfg["text_model_path"]),
        audio_model_path=resolve_project_path(audio_model_path),
        audio_encoder_type=audio_encoder_type,
        audio_num_tokens=model_cfg.get("audio_num_tokens", 4),
        audio_encoder_dtype=model_cfg.get("audio_encoder_dtype"),
        audio_keep_sequence=model_cfg.get("audio_keep_sequence", False),
        audio_max_condition_tokens=model_cfg.get("audio_max_condition_tokens"),
        embed_dim=model_cfg.get("embed_dim", 256),
        condition_dim=model_cfg.get("condition_dim", model_cfg.get("embed_dim", 256)),
        visual_token_grid=model_cfg.get("visual_token_grid", 2),
        visual_token_stages=tuple(model_cfg.get("visual_token_stages", [1, 2])),
        visual_use_global_token=model_cfg.get("visual_use_global_token", True),
        fusion_position=model_cfg.get("fusion_position", "post_encoder"),
        in_backbone_num_heads=model_cfg.get("in_backbone_num_heads", 8),
        in_backbone_dropout=model_cfg.get("in_backbone_dropout", 0.0),
        use_cross_scale_refiner=model_cfg.get("use_cross_scale_refiner", True),
        in_backbone_fusion_type=model_cfg.get("in_backbone_fusion_type", "old_fusion"),
        gate_mode=gate_mode,
        freeze_text=model_cfg.get("freeze_text", False),
        text_train_layers=model_cfg.get("text_train_layers"),
        freeze_audio=model_cfg.get("freeze_audio", True),
        use_audio=model_cfg.get("use_audio", True),
    )
    return model


def modality_flags(modality: str):
    return {
        "text": modality in ("text", "text_audio", "audio_text", "omni"),
        "audio": modality in ("audio", "text_audio", "audio_text", "omni"),
        "visual": modality in ("visual", "omni"),
    }


def set_module_trainable(module, trainable: bool):
    if module is None:
        return
    for parameter in module.parameters():
        parameter.requires_grad = bool(trainable and parameter.requires_grad)


def configure_modality_trainability(model, modality: str):
    flags = modality_flags(modality)
    set_module_trainable(getattr(model, "text_encoder", None), flags["text"])
    set_module_trainable(getattr(model, "audio_encoder", None), flags["audio"])
    set_module_trainable(getattr(model, "visual_token_encoder", None), flags["visual"])


def normalize_state_dict_keys(state_dict):
    out = {}
    for key, value in state_dict.items():
        clean_key = key[len("module.") :] if key.startswith("module.") else key
        out[clean_key] = value
    return out


def maybe_load_audio_tower(model, device, modality):
    base_model = unwrap_model(model)
    if modality in ("audio", "text_audio", "audio_text", "omni") and getattr(base_model, "audio_encoder", None) is not None:
        base_model.audio_encoder._ensure_loaded(device)


def load_model_checkpoint(model, checkpoint_path, device=torch.device("cpu"), modality="omni"):
    checkpoint_path = resolve_project_path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = normalize_state_dict_keys(checkpoint.get("model", checkpoint))
    has_audio_tower = any(key.startswith("audio_encoder.encoder.") for key in state_dict)
    if has_audio_tower:
        maybe_load_audio_tower(model, device, modality)
    message = unwrap_model(model).load_state_dict(state_dict, strict=False)
    allowed_missing = tuple(key for key in message.missing_keys if key.startswith("visual_token_encoder."))
    allowed_unexpected = tuple(key for key in message.unexpected_keys if key.startswith(("visual_prompt_encoder.", "visual_matching.")))
    bad_missing = [key for key in message.missing_keys if key not in allowed_missing]
    bad_unexpected = [key for key in message.unexpected_keys if key not in allowed_unexpected]
    if bad_missing or bad_unexpected:
        raise RuntimeError(f"Checkpoint mismatch. missing={bad_missing[:8]}, unexpected={bad_unexpected[:8]}")
    return checkpoint


def make_experiment_name(cfg, gate_mode, modality, user_name=None):
    if user_name:
        return user_name
    swanlab_cfg = cfg.get("swanlab", {})
    if swanlab_cfg.get("experiment_name"):
        return swanlab_cfg["experiment_name"]
    train_cfg = cfg.get("train", {})
    return (
        f"{modality}-{gate_mode}"
        f"-bs{train_cfg.get('batch_size', 2)}"
        f"-lr{train_cfg.get('lr', 3e-5)}"
        f"-ep{train_cfg.get('epochs', 40)}"
    )


def init_swanlab(cfg, experiment_name, disabled=False, rank=0):
    swanlab_cfg = cfg.get("swanlab", {})
    if disabled or not is_main_process(rank) or not swanlab_cfg.get("enable", True):
        return None
    if swanlab is None:
        print("SwanLab is not installed; training continues without SwanLab logging.")
        return None
    api_key = swanlab_cfg.get("api_key") or os.environ.get("SWANLAB_API_KEY")
    project = swanlab_cfg.get("project") or SWANLAB_PROJECT
    mode = swanlab_cfg.get("mode")
    if api_key:
        try:
            swanlab.login(api_key=api_key)
        except Exception as exc:
            print(f"SwanLab login failed: {exc}. Training continues without SwanLab logging.")
            return None
    init_kwargs = {"project": project, "config": cfg}
    if mode:
        init_kwargs["mode"] = mode
    try:
        swanlab.init(**init_kwargs, experiment_name=experiment_name)
    except TypeError:
        try:
            swanlab.init(**init_kwargs, name=experiment_name)
        except TypeError:
            swanlab.init(project=project)
    return swanlab


def log_swanlab(run, metrics, step=None):
    if run is None:
        return
    try:
        if step is None:
            run.log(metrics)
        else:
            run.log(metrics, step=step)
    except TypeError:
        run.log(metrics)


def finish_swanlab(run):
    if run is not None and hasattr(run, "finish"):
        run.finish()


class DistributedEvalSampler(Sampler[int]):
    def __init__(self, dataset, rank: int, world_size: int):
        self.indices = list(range(rank, len(dataset), world_size))

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def split_mode_for_modality(modality: str, default_mode: str, split: str = "train"):
    if modality in ("text", "audio", "text_audio", "audio_text"):
        return "text_audio"
    if modality == "visual":
        return "visual"
    if modality == "omni":
        return default_mode if split == "train" else "omni"
    return default_mode


def build_loader(
    cfg, split, shuffle, is_distributed=False, rank=0, world_size=1, modality=None,
    audio_source_override=None,
):
    data_cfg = cfg["data"]
    modality = modality or cfg.get("train", {}).get("modality", "omni")
    split_mode = split_mode_for_modality(modality, data_cfg.get("split_mode", "omni_with_negative"), split=split)
    audio_source = audio_source_override or data_cfg.get(f"{split}_audio_source", data_cfg.get("audio_source", "random"))
    audio_manifest = data_cfg.get("audio_noise_manifest")
    ratio_key = f"{split}_audio_noise_ratio"
    if audio_source_override is None and ratio_key in data_cfg:
        ratio = int(data_cfg[ratio_key])
        if ratio not in {0, 25, 50, 75, 100}:
            raise ValueError(f"{ratio_key} must be one of 0, 25, 50, 75, 100")
        if ratio == 0:
            audio_source, audio_manifest = "clean", None
        elif ratio == 100:
            audio_source, audio_manifest = "mixed", None
        else:
            audio_source = "fixed_mixed"
            manifest_dir = data_cfg.get("audio_noise_manifest_dir", data_cfg["data_root"])
            audio_manifest = str(Path(manifest_dir) / f"audio_noise_manifest_{ratio}pct.json")
    ds = OmniRSegDataset(
        data_root=data_cfg["data_root"],
        refsfile=data_cfg.get("refsfile"),
        instancesfile=data_cfg.get("instancesfile"),
        visual_reference_bank=data_cfg.get("visual_reference_bank"),
        split_indices_file=data_cfg.get("split_indices_file"),
        split=split,
        split_mode=split_mode,
        image_size=data_cfg.get("image_size", 896),
        max_tokens=data_cfg.get("max_tokens", 50),
        tokenizer_path=resolve_project_path(cfg["model"]["text_model_path"]),
        audio_source=audio_source,
        mixed_audio_prob=data_cfg.get("mixed_audio_prob", 0.5),
        audio_noise_manifest=resolve_project_path(audio_manifest),
        include_visual_prompt=data_cfg.get("include_visual_prompt", modality in {"visual", "omni"}),
        use_visual_reference_bank=data_cfg.get("use_visual_reference_bank", True),
        visual_prompt_types=data_cfg.get("visual_prompt_types", "all"),
        visual_prompt_crop=data_cfg.get("visual_prompt_crop"),
        modality=modality,
        include_negative_samples=data_cfg.get(f"include_negative_{split}", data_cfg.get("include_negative_samples", True)),
        deterministic_eval_text=data_cfg.get("deterministic_eval_text", True),
    )
    sampler = None
    loader_shuffle = shuffle
    if is_distributed:
        if split == "train":
            sampler = DistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=shuffle, drop_last=False,
                seed=int(cfg.get("train", {}).get("seed", 2401)),
            )
        else:
            sampler = DistributedEvalSampler(ds, rank=rank, world_size=world_size)
        loader_shuffle = False
    loader = build_dataloader(
        ds,
        batch_size=cfg["train"]["batch_size"],
        workers=cfg["train"].get("workers", 4),
        shuffle=loader_shuffle,
        sampler=sampler,
    )
    return loader, sampler


def evaluation_specs(cfg, train_modality):
    """Return (metric name, model modality, optional audio source) eval specifications."""
    if train_modality != "omni":
        return [(train_modality, train_modality, None)]
    conditions = cfg["train"].get("omni_eval_modalities", ["text", "visual", "audio", "omni"])
    specs = []
    for condition in conditions:
        if condition == "audio_mixed":
            specs.append((condition, "audio", "mixed"))
        elif condition == "audio_clean":
            specs.append((condition, "audio", "clean"))
        elif condition in {"text", "visual", "audio", "omni"}:
            specs.append((condition, condition, None))
        else:
            raise ValueError(f"Unsupported omni_eval_modalities entry: {condition}")
    return specs


def forward_batch(model, batch, modality, detach_condition_tokens=False):
    return model(
        image=batch["image"],
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        audio_path=batch["audio_path"],
        visual_prompt_image=batch["visual_prompt_image"],
        visual_prompt_bbox=batch["visual_prompt_bbox"],
        visual_prompt_valid=batch["visual_prompt_valid"],
        visual_prompt_mask=batch["visual_prompt_mask"],
        visual_prompt_scribble=batch["visual_prompt_scribble"],
        modality=modality,
        detach_condition_tokens=detach_condition_tokens,
    )


def reduce_tensor(values, device, is_distributed):
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    if is_distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def loss_kwargs(cfg):
    return dict(cfg.get("loss", {}))


def metric_decode_cfg(cfg):
    eval_cfg = cfg.get("eval", {})
    return eval_cfg.get("mask_decode", "argmax"), eval_cfg.get("mask_threshold", 0.5)


def is_no_decay_parameter(name: str) -> bool:
    lower = name.lower()
    return name.endswith("bias") or "norm" in lower or "bn" in lower


def append_param_group(param_groups, named_params, *, lr: float, weight_decay: float, name: str) -> None:
    decay_params = []
    no_decay_params = []
    for param_name, parameter in named_params:
        if not parameter.requires_grad:
            continue
        if is_no_decay_parameter(param_name):
            no_decay_params.append(parameter)
        else:
            decay_params.append(parameter)
    if decay_params:
        param_groups.append({"params": decay_params, "lr": lr, "weight_decay": weight_decay, "name": name})
    if no_decay_params:
        param_groups.append({"params": no_decay_params, "lr": lr, "weight_decay": 0.0, "name": f"{name}_no_decay"})


def build_optimizer_params(model, cfg, rank=0):
    train_cfg = cfg.get("train", {})
    weight_decay = train_cfg.get("weight_decay", 1e-2)
    base_lr = train_cfg.get("lr", 3e-5)
    flags = modality_flags(train_cfg.get("modality", "omni"))
    specs = [
        ("image_encoder", getattr(model, "image_encoder", None), train_cfg.get("backbone_lr", 1e-5)),
        ("decoder", getattr(model, "decoder", None), train_cfg.get("decoder_lr", 5e-5)),
        ("fusion", getattr(model, "fusion", None), train_cfg.get("fusion_lr", 5e-5)),
    ]
    if cfg.get("model", {}).get("fusion_position", "post_encoder") == "post_encoder":
        specs.append(("cross_attn", getattr(model, "cross_attn", None), train_cfg.get("fusion_lr", 5e-5)))
    if flags["text"]:
        specs.append(("text_encoder", getattr(model, "text_encoder", None), train_cfg.get("text_lr", 5e-6)))
    if flags["visual"]:
        specs.append(("visual_token_encoder", getattr(model, "visual_token_encoder", None), train_cfg.get("fusion_lr", 5e-5)))
    if flags["audio"]:
        specs.append(("audio_encoder", getattr(model, "audio_encoder", None), train_cfg.get("audio_lr", train_cfg.get("fusion_lr", 5e-5))))
    param_groups = []
    seen = set()
    for group_name, module, lr in specs:
        if module is None:
            continue
        named_params = []
        for name, parameter in module.named_parameters():
            if id(parameter) in seen:
                continue
            seen.add(id(parameter))
            named_params.append((f"{group_name}.{name}", parameter))
        append_param_group(param_groups, named_params, lr=lr, weight_decay=weight_decay, name=group_name)

    leftover = []
    for name, parameter in model.named_parameters():
        if id(parameter) not in seen:
            seen.add(id(parameter))
            leftover.append((name, parameter))
    append_param_group(param_groups, leftover, lr=base_lr, weight_decay=weight_decay, name="other")

    if is_main_process(rank):
        print("Optimizer parameter groups:")
        for group in param_groups:
            num_params = sum(parameter.numel() for parameter in group["params"])
            print(f"  {group['name']}: lr={group['lr']}, weight_decay={group['weight_decay']}, params={num_params}")
    return param_groups


def build_scheduler(optimizer, train_loader, cfg):
    train_cfg = cfg.get("train", {})
    if train_cfg.get("scheduler", "poly") != "poly":
        return None
    total_iterations = max(1, len(train_loader) * train_cfg.get("epochs", 40))
    power = train_cfg.get("poly_power", 0.9)
    return LambdaLR(optimizer, lambda step: max(0.0, 1.0 - step / total_iterations) ** power)


def _clear_module_grads(module):
    if module is None:
        return
    for parameter in module.parameters():
        parameter.grad = None


def _clear_aux_output_grads(model, gdl_cfg):
    """Keep auxiliary gradients out of the shared fusion/output pathway."""
    if gdl_cfg.get("clear_aux_fusion_grads", True):
        _clear_module_grads(getattr(model, "fusion", None))
        _clear_module_grads(getattr(model, "cross_attn", None))
        image_encoder = getattr(model, "image_encoder", None)
        if image_encoder is not None:
            _clear_module_grads(getattr(image_encoder, "stage_fusions", None))
            _clear_module_grads(getattr(image_encoder, "cross_scale_refiner", None))
    if gdl_cfg.get("clear_aux_decoder_grads", True):
        _clear_module_grads(getattr(model, "decoder", None))
    # Disabled by default: EUPE is shared by target and visual-support images.
    if gdl_cfg.get("clear_aux_shared_image_grads", False):
        _clear_module_grads(getattr(model, "image_encoder", None))


def _module_grad_norm(module):
    if module is None:
        return 0.0
    squared_norm = None
    for parameter in module.parameters():
        if parameter.grad is None:
            continue
        value = parameter.grad.detach().float().pow(2).sum()
        squared_norm = value if squared_norm is None else squared_norm + value
    return float(squared_norm.sqrt()) if squared_norm is not None else 0.0


def _auxiliary_modality(batch_index, epoch, loader_length, gdl_cfg):
    """Return the same auxiliary schedule on every DDP rank.

    This must not depend on rank-local batch contents.  Otherwise one rank can
    skip a backward/all-reduce that other ranks perform, deadlocking NCCL.
    """
    schedule = gdl_cfg.get("aux_schedule", "round_robin")
    modalities = ["text", "audio", "visual"]
    if schedule == "all":
        return modalities
    if schedule != "round_robin":
        raise ValueError("gdl.aux_schedule must be 'round_robin' or 'all'.")
    return [modalities[(epoch * max(loader_length, 1) + batch_index) % len(modalities)]]


def _masked_aux_loss(logits, batch, aux_modality, loss_cfg, gdl_cfg):
    per_sample_kwargs = {key: value for key, value in loss_cfg.items() if key != "dice_reduction"}
    per_sample = segmentation_loss_per_sample(logits, batch["mask"], **per_sample_kwargs)
    if aux_modality == "visual" and gdl_cfg.get("visual_aux_only_ok", True):
        keep = batch["visual_only_ok"].bool()
        if bool(keep.any()):
            return per_sample[keep].mean()
        # All ranks must still run a backward through the visual branch.  This
        # connected zero has exactly zero gradient but preserves DDP's identical
        # parameter-use and collective order on every rank.
        return per_sample.sum() * 0.0
    return per_sample.mean()


def train_one_epoch(model, loader, optimizer, lr_scheduler, device, modality, loss_cfg, gdl_cfg,
                    epoch=0, metric_decode="argmax", mask_threshold=0.5, amp=False,
                    is_distributed=False, rank=0):
    model.train()
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    enabled = bool(gdl_cfg.get("enable", False) and modality == "omni" and epoch >= int(gdl_cfg.get("warmup_epochs", 0)))
    totals = {key: 0.0 for key in (
        "loss", "miou_sum", "inter_sum", "union_sum", "sample_count", "gate_text", "gate_audio",
        "gate_visual", "gate_count", "batches", "gdl_aux_loss", "gdl_aux_count", "gdl_text_steps",
        "gdl_audio_steps", "gdl_visual_steps", "gdl_text_grad", "gdl_audio_grad", "gdl_visual_grad",
    )}
    pbar = tqdm(loader, desc="train", dynamic_ncols=True, disable=not is_main_process(rank))
    for batch_index, batch in enumerate(pbar):
        batch = move_batch(batch, device)
        optimizer.zero_grad(set_to_none=True)
        aux_losses = []
        aux_modalities = _auxiliary_modality(batch_index, epoch, len(loader), gdl_cfg) if enabled else []
        # Each auxiliary is its own forward graph.  It updates only the
        # modality path; fusion/output gradients are removed before L_omni.
        for aux_modality in aux_modalities:
            with torch.cuda.amp.autocast(enabled=amp):
                aux_out = forward_batch(model, batch, aux_modality, detach_condition_tokens=False)
                aux_loss = _masked_aux_loss(aux_out["logits"], batch, aux_modality, loss_cfg, gdl_cfg)
                alpha = float(gdl_cfg.get(f"alpha_{aux_modality}", 1.0))
                scaled_aux_loss = alpha * aux_loss if aux_loss is not None else None
            if scaled_aux_loss is not None:
                scaler.scale(scaled_aux_loss).backward()
                aux_losses.append(float(scaled_aux_loss.detach()))
                totals[f"gdl_{aux_modality}_steps"] += 1.0
        if aux_losses:
            _clear_aux_output_grads(unwrap_model(model), gdl_cfg)

        with torch.cuda.amp.autocast(enabled=amp):
            out = forward_batch(
                model, batch, modality,
                detach_condition_tokens=enabled and bool(gdl_cfg.get("detach_omni_condition_tokens", True)),
            )
            loss, _ = segmentation_loss(out["logits"], batch["mask"], **loss_cfg)
        scaler.scale(loss).backward()
        # Modality encoders only have surviving auxiliary gradients when token
        # detachment is enabled, so these are directly useful diagnostics.
        scaler.unscale_(optimizer)
        base_model = unwrap_model(model)
        totals["gdl_text_grad"] += _module_grad_norm(getattr(base_model, "text_encoder", None)) if enabled else 0.0
        totals["gdl_audio_grad"] += _module_grad_norm(getattr(base_model, "audio_encoder", None)) if enabled else 0.0
        totals["gdl_visual_grad"] += _module_grad_norm(getattr(base_model, "visual_token_encoder", None)) if enabled else 0.0
        scaler.step(optimizer)
        scaler.update()
        if lr_scheduler is not None:
            lr_scheduler.step()
        miou_sum, inter_sum, union_sum, sample_count = mask_metric_sums(
            out["logits"].detach(), batch["mask"], threshold=mask_threshold, decode=metric_decode
        )
        totals["loss"] += float(loss.detach())
        totals["gdl_aux_loss"] += sum(aux_losses)
        totals["gdl_aux_count"] += float(len(aux_losses))
        totals["miou_sum"] += miou_sum
        totals["inter_sum"] += inter_sum
        totals["union_sum"] += union_sum
        totals["sample_count"] += sample_count
        gate_weights = out.get("gate_weights")
        if gate_weights is not None:
            gate_sum = gate_weights.detach().sum(dim=0).cpu()
            totals["gate_text"] += float(gate_sum[0])
            totals["gate_audio"] += float(gate_sum[1])
            totals["gate_visual"] += float(gate_sum[2])
            totals["gate_count"] += float(gate_weights.shape[0])
        totals["batches"] += 1.0
    keys = list(totals)
    reduced = reduce_tensor([totals[key] for key in keys], device, is_distributed)
    totals = dict(zip(keys, reduced))
    miou = 100.0 * totals["miou_sum"] / totals["sample_count"] if totals["sample_count"] > 0 else 0.0
    oiou = 100.0 * totals["inter_sum"] / totals["union_sum"] if totals["union_sum"] > 0 else 0.0
    stats = {"loss": totals["loss"] / max(totals["batches"], 1.0), "mIoU": miou, "oIoU": oiou}
    if totals["gate_count"] > 0:
        stats.update({"gate/text": totals["gate_text"] / totals["gate_count"], "gate/audio": totals["gate_audio"] / totals["gate_count"], "gate/visual": totals["gate_visual"] / totals["gate_count"]})
    if enabled:
        stats.update({
            "gdl/aux_loss": totals["gdl_aux_loss"] / max(totals["gdl_aux_count"], 1.0),
            "gdl/text_steps": totals["gdl_text_steps"], "gdl/audio_steps": totals["gdl_audio_steps"], "gdl/visual_steps": totals["gdl_visual_steps"],
            "grad/aux_text_encoder": totals["gdl_text_grad"] / max(totals["batches"], 1.0),
            "grad/aux_audio_encoder": totals["gdl_audio_grad"] / max(totals["batches"], 1.0),
            "grad/aux_visual_encoder": totals["gdl_visual_grad"] / max(totals["batches"], 1.0),
        })
    return stats

@torch.no_grad()
def evaluate(model, loader, device, modality, loss_cfg, metric_decode="argmax", mask_threshold=0.5, is_distributed=False, rank=0):
    model.eval()
    totals = {
        "loss": 0.0,
        "miou_sum": 0.0,
        "inter_sum": 0.0,
        "union_sum": 0.0,
        "sample_count": 0.0,
        "gate_text": 0.0,
        "gate_audio": 0.0,
        "gate_visual": 0.0,
        "gate_count": 0.0,
        "batches": 0.0,
    }
    pbar = tqdm(loader, desc="val", dynamic_ncols=True, disable=not is_main_process(rank))
    for batch in pbar:
        batch = move_batch(batch, device)
        out = forward_batch(model, batch, modality)
        loss, _ = segmentation_loss(out["logits"], batch["mask"], **loss_cfg)
        miou_sum, inter_sum, union_sum, sample_count = mask_metric_sums(
            out["logits"], batch["mask"], threshold=mask_threshold, decode=metric_decode
        )
        totals["loss"] += float(loss)
        totals["miou_sum"] += miou_sum
        totals["inter_sum"] += inter_sum
        totals["union_sum"] += union_sum
        totals["sample_count"] += sample_count
        gate_weights = out.get("gate_weights")
        if gate_weights is not None:
            gate_sum = gate_weights.detach().sum(dim=0).cpu()
            totals["gate_text"] += float(gate_sum[0])
            totals["gate_audio"] += float(gate_sum[1])
            totals["gate_visual"] += float(gate_sum[2])
            totals["gate_count"] += float(gate_weights.shape[0])
        totals["batches"] += 1.0
    loss_sum, miou_sum, inter_sum, union_sum, sample_count, gate_text, gate_audio, gate_visual, gate_count, batches = reduce_tensor(
        [
            totals["loss"],
            totals["miou_sum"],
            totals["inter_sum"],
            totals["union_sum"],
            totals["sample_count"],
            totals["gate_text"],
            totals["gate_audio"],
            totals["gate_visual"],
            totals["gate_count"],
            totals["batches"],
        ],
        device,
        is_distributed,
    )
    miou = 100.0 * miou_sum / sample_count if sample_count > 0 else 0.0
    oiou = 100.0 * inter_sum / union_sum if union_sum > 0 else 0.0
    stats = {"loss": loss_sum / max(batches, 1.0), "mIoU": miou, "oIoU": oiou}
    if gate_count > 0:
        stats.update({
            "gate/text": gate_text / gate_count,
            "gate/audio": gate_audio / gate_count,
            "gate/visual": gate_visual / gate_count,
        })
    return stats


def move_optimizer_state_to_device(optimizer, device):
    """Move tensors restored with map_location='cpu' onto the active device."""
    def move(value):
        if torch.is_tensor(value):
            return value.to(device)
        if isinstance(value, dict):
            return {key: move(item) for key, item in value.items()}
        if isinstance(value, list):
            return [move(item) for item in value]
        if isinstance(value, tuple):
            return tuple(move(item) for item in value)
        return value

    for parameter, state in list(optimizer.state.items()):
        optimizer.state[parameter] = move(state)


def capture_rng_state(device):
    numpy_state = np.random.get_state()
    state = {
        "python": random.getstate(),
        # Store NumPy's uint32 array as built-in values so PyTorch >= 2.6 can
        # read the checkpoint with its default weights_only=True safe loader.
        "numpy": (
            numpy_state[0], numpy_state[1].tolist(), numpy_state[2],
            numpy_state[3], numpy_state[4],
        ),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["cuda"] = torch.cuda.get_rng_state(device)
    return state


def collect_rng_states(device, is_distributed, world_size):
    local_state = capture_rng_state(device)
    if not is_distributed:
        return [local_state]
    states = [None] * world_size
    dist.all_gather_object(states, local_state)
    return states


def restore_rng_state(state, device):
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state((
        numpy_state[0], np.asarray(numpy_state[1], dtype=np.uint32),
        numpy_state[2], numpy_state[3], numpy_state[4],
    ))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda" and "cuda" in state:
        torch.cuda.set_rng_state(state["cuda"], device)


def restore_training_checkpoint(optimizer, scheduler, checkpoint, device):
    required = [key for key in ("optimizer", "epoch") if key not in checkpoint]
    if scheduler is not None and "lr_scheduler" not in checkpoint:
        required.append("lr_scheduler")
    if required:
        raise RuntimeError(
            "The resume checkpoint is missing training state: " + ", ".join(required)
            + ". Use --checkpoint for weights-only loading."
        )
    optimizer.load_state_dict(checkpoint["optimizer"])
    move_optimizer_state_to_device(optimizer, device)
    if scheduler is not None:
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
    start_epoch = int(checkpoint["epoch"]) + 1
    best_iou = float(checkpoint.get("best_iou", -1.0))
    best_avg_oiou = float(checkpoint.get("best_avg_oiou", -1.0))
    best_avg_miou = float(checkpoint.get("best_avg_miou", -1.0))
    return start_epoch, best_iou, best_avg_oiou, best_avg_miou


def save_checkpoint(
    model, optimizer, scheduler, epoch, cfg, path, best_iou,
    rng_states=None, best_avg_oiou=-1.0, best_avg_miou=-1.0,
):
    ckpt = {
        "checkpoint_version": 4,
        "model": unwrap_model(model).state_dict(),
        "optimizer": optimizer.state_dict(),
        "epoch": epoch,
        "best_iou": float(best_iou),
        "best_avg_oiou": float(best_avg_oiou),
        "best_avg_miou": float(best_avg_miou),
        "config": cfg,
    }
    if rng_states is not None:
        ckpt["rng_states"] = rng_states
    if scheduler is not None:
        ckpt["lr_scheduler"] = scheduler.state_dict()
    # Atomic replacement keeps the previous checkpoint usable if the process is
    # interrupted while the new multi-GB checkpoint is being written.
    path = Path(path)
    temporary_path = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    try:
        torch.save(ckpt, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def main():
    args = parse_args()
    is_distributed, rank, world_size, local_rank, device = init_distributed(args)
    try:
        cfg = load_config(resolve_project_path(args.config))
        apply_train_overrides(cfg, args)
        if args.swanlab_project:
            cfg.setdefault("swanlab", {})["project"] = args.swanlab_project
        seed = int(cfg.get("train", {}).get("seed", 2401))
        seed_everything(seed)
        cfg.setdefault("train", {})["seed"] = seed
        if is_main_process(rank):
            print(f"Global seed: {seed} (deterministic cuDNN enabled)")
        gate_mode = args.gate_mode or cfg["model"].get("gate_mode", "dynamic")
        modality = args.modality or cfg["train"].get("modality", "omni")
        cfg["model"]["gate_mode"] = gate_mode
        cfg["train"]["modality"] = modality
        cfg["train"]["distributed"] = is_distributed
        cfg["train"]["world_size"] = world_size
        output_dir = Path(resolve_project_path(cfg["train"].get("output_dir", "checkpoints/omnirseg")))
        if is_main_process(rank):
            output_dir.mkdir(parents=True, exist_ok=True)
        if is_distributed:
            dist.barrier(device_ids=[local_rank])

        experiment_name = make_experiment_name(cfg, gate_mode, modality, args.experiment_name)
        run = init_swanlab(cfg, experiment_name, disabled=args.disable_swanlab or args.eval_only, rank=rank)

        train_loader, train_sampler = build_loader(cfg, "train", shuffle=True, is_distributed=is_distributed, rank=rank, world_size=world_size)
        # Omni training evaluates every configured prompt condition. Audio-only
        # clean/mixed entries share a model modality but use different sources.
        validation_specs = evaluation_specs(cfg, modality)
        val_loaders = {
            eval_name: (eval_modality, build_loader(
                cfg, "val", shuffle=False, is_distributed=is_distributed, rank=rank, world_size=world_size,
                modality=eval_modality, audio_source_override=audio_source,
            )[0])
            for eval_name, eval_modality, audio_source in validation_specs
        }
        model = build_model(cfg, gate_mode).to(device)
        maybe_load_audio_tower(model, device, modality)
        configure_modality_trainability(model, modality)
        resume_checkpoint = None
        if args.resume:
            resume_checkpoint = load_model_checkpoint(model, args.resume, device=device, modality=modality)
        elif args.checkpoint:
            load_model_checkpoint(model, args.checkpoint, device=device, modality=modality)
        if is_distributed and cfg["train"].get("sync_batchnorm", True):
            model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)
            if is_main_process(rank):
                print("Converted BatchNorm layers to SyncBatchNorm.")
        if is_distributed:
            model = DistributedDataParallel(
                model,
                device_ids=[local_rank],
                output_device=local_rank,
                find_unused_parameters=cfg["train"].get("find_unused_parameters", True),
            )
        base_model = unwrap_model(model)
        optimizer = AdamW(build_optimizer_params(base_model, cfg, rank=rank), amsgrad=cfg["train"].get("amsgrad", False))
        lr_scheduler = build_scheduler(optimizer, train_loader, cfg)
        start_epoch = 0
        best_iou = -1.0
        best_avg_oiou = -1.0
        best_avg_miou = -1.0
        if resume_checkpoint is not None:
            (
                start_epoch, best_iou, best_avg_oiou, best_avg_miou,
            ) = restore_training_checkpoint(optimizer, lr_scheduler, resume_checkpoint, device)
            rng_states = resume_checkpoint.get("rng_states")
            if rng_states is not None:
                if len(rng_states) != world_size:
                    raise RuntimeError(
                        f"Resume checkpoint used {len(rng_states)} ranks, but this run uses {world_size}. "
                        "Resume with the same number of processes."
                    )
                restore_rng_state(rng_states[rank], device)
            elif is_main_process(rank):
                print("Warning: this legacy checkpoint has no RNG state; training state is restored but continuation is not bitwise exact.")
            if "best_iou" not in resume_checkpoint and is_main_process(rank):
                print(
                    "Warning: this legacy checkpoint has no best_iou; best-model tracking "
                    "restarts from -1. Future checkpoints preserve it."
                )
            if is_main_process(rank):
                print(
                    f"Resumed training from {resolve_project_path(args.resume)}: "
                    f"completed_epoch={start_epoch}, next_epoch={start_epoch + 1}, "
                    f"best_omni_mIoU={best_iou:.4f}, "
                    f"best_avg_oIoU={best_avg_oiou:.4f}, "
                    f"best_avg_mIoU={best_avg_miou:.4f}"
                )
            del resume_checkpoint
        loss_cfg = loss_kwargs(cfg)
        gdl_cfg = cfg.get("gdl", {})
        if modality != "omni" and gdl_cfg.get("enable", False) and is_main_process(rank):
            print("GDL is configured but only applies to modality=omni; running standard training.")
        metric_decode, mask_threshold = metric_decode_cfg(cfg)

        if args.eval_only:
            stats_by_modality = {
                eval_modality: evaluate(
                    model, loader, device, eval_modality, loss_cfg, metric_decode=metric_decode,
                    mask_threshold=mask_threshold, is_distributed=is_distributed, rank=rank,
                )
                for eval_modality, loader in val_loaders.items()
            }
            if is_main_process(rank):
                print({"val": stats_by_modality})
            finish_swanlab(run)
            return

        epochs = cfg["train"].get("epochs", 40)
        if start_epoch >= epochs and is_main_process(rank):
            print(f"Checkpoint already completed {start_epoch} epochs; target --epochs is {epochs}.")
        for epoch in range(start_epoch, epochs):
            if isinstance(train_sampler, DistributedSampler):
                train_sampler.set_epoch(epoch)
            train_stats = train_one_epoch(
                model, train_loader, optimizer, lr_scheduler, device, modality, loss_cfg, gdl_cfg, epoch=epoch,
                metric_decode=metric_decode, mask_threshold=mask_threshold, amp=cfg["train"].get("amp", False),
                is_distributed=is_distributed, rank=rank
            )
            eval_interval = cfg["train"].get("eval_interval", 8)
            should_evaluate = epoch == 0 or (eval_interval > 0 and (epoch + 1) % eval_interval == 0)
            val_stats_by_modality = None
            if should_evaluate:
                val_stats_by_modality = {
                    eval_modality: evaluate(
                        model, loader, device, forward_modality, loss_cfg, metric_decode=metric_decode,
                        mask_threshold=mask_threshold, is_distributed=is_distributed, rank=rank,
                    )
                    for eval_modality, (forward_modality, loader) in val_loaders.items()
                }
            selection_stats = (val_stats_by_modality or {}).get("omni" if modality == "omni" else modality)
            is_new_best = selection_stats is not None and selection_stats["mIoU"] > best_iou
            if is_new_best:
                best_iou = selection_stats["mIoU"]
            average_modalities = ("text", "visual", "audio", "omni")
            avg_oiou = None
            avg_miou = None
            if modality == "omni" and val_stats_by_modality is not None and all(
                name in val_stats_by_modality for name in average_modalities
            ):
                avg_oiou = sum(
                    float(val_stats_by_modality[name]["oIoU"])
                    for name in average_modalities
                ) / len(average_modalities)
                avg_miou = sum(
                    float(val_stats_by_modality[name]["mIoU"])
                    for name in average_modalities
                ) / len(average_modalities)
            is_new_best_avg_oiou = avg_oiou is not None and avg_oiou > best_avg_oiou
            if is_new_best_avg_oiou:
                best_avg_oiou = avg_oiou
            is_new_best_avg_miou = avg_miou is not None and avg_miou > best_avg_miou
            if is_new_best_avg_miou:
                best_avg_miou = avg_miou
            if is_main_process(rank):
                print(f"epoch={epoch + 1} train={train_stats} val={val_stats_by_modality if val_stats_by_modality is not None else 'skipped'}")
                metrics = {
                    "train/loss": train_stats["loss"],
                    "train/mIoU": train_stats["mIoU"],
                    "train/oIoU": train_stats["oIoU"],
                    "train/lr": optimizer.param_groups[0]["lr"],
                    "epoch": epoch + 1,
                    "world_size": world_size,
                }
                for key, value in train_stats.items():
                    if key.startswith(("gate/", "gdl/", "grad/")):
                        metrics[f"train/{key}"] = value
                if val_stats_by_modality is not None:
                    for eval_modality, stats in val_stats_by_modality.items():
                        for metric_name, value in stats.items():
                            metrics[f"val/{eval_modality}/{metric_name}"] = value
                if avg_oiou is not None:
                    metrics["val/average/oIoU"] = avg_oiou
                if avg_miou is not None:
                    metrics["val/average/mIoU"] = avg_miou
                log_swanlab(run, metrics, step=epoch + 1)
            # Capture every rank after logging and before checkpoint I/O. The
            # following barrier prevents fast ranks from entering the next epoch
            # while rank 0 is writing the large checkpoint.
            if is_distributed:
                dist.barrier(device_ids=[local_rank])
            rng_states = collect_rng_states(device, is_distributed, world_size)
            if is_main_process(rank):
                if is_new_best:
                    save_checkpoint(
                        model, optimizer, lr_scheduler, epoch, cfg,
                        output_dir / "best.pth", best_iou, rng_states,
                        best_avg_oiou=best_avg_oiou,
                        best_avg_miou=best_avg_miou,
                    )
                if is_new_best_avg_oiou:
                    save_checkpoint(
                        model, optimizer, lr_scheduler, epoch, cfg,
                        output_dir / "best_avg_oiou.pth", best_iou, rng_states,
                        best_avg_oiou=best_avg_oiou,
                        best_avg_miou=best_avg_miou,
                    )
                if is_new_best_avg_miou:
                    save_checkpoint(
                        model, optimizer, lr_scheduler, epoch, cfg,
                        output_dir / "best_avg_miou.pth", best_iou, rng_states,
                        best_avg_oiou=best_avg_oiou,
                        best_avg_miou=best_avg_miou,
                    )
                save_checkpoint(
                    model, optimizer, lr_scheduler, epoch, cfg,
                    output_dir / "last.pth", best_iou, rng_states,
                    best_avg_oiou=best_avg_oiou,
                    best_avg_miou=best_avg_miou,
                )
            if is_distributed:
                dist.barrier(device_ids=[local_rank])

        if modality == "omni" and cfg["train"].get("omni_final_test", True):
            if is_distributed:
                dist.barrier(device_ids=[local_rank])
            best_path = output_dir / "best.pth"
            if best_path.exists():
                load_model_checkpoint(model, str(best_path), device=device, modality="omni")
            test_results = {}
            for eval_name, eval_modality, audio_source in validation_specs:
                test_loader, _ = build_loader(
                    cfg, "test", shuffle=False, is_distributed=is_distributed, rank=rank, world_size=world_size,
                    modality=eval_modality, audio_source_override=audio_source,
                )
                test_results[eval_name] = evaluate(
                    model, test_loader, device, eval_modality, loss_cfg, metric_decode=metric_decode,
                    mask_threshold=mask_threshold, is_distributed=is_distributed, rank=rank,
                )
            if is_main_process(rank):
                print({"test": test_results})
                with open(output_dir / "final_test_metrics.json", "w", encoding="utf-8") as f:
                    json.dump(test_results, f, indent=2)
        finish_swanlab(run)
    finally:
        cleanup_distributed(is_distributed, local_rank=local_rank)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
