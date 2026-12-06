from __future__ import annotations

import argparse
import os
from pathlib import Path

import torch
import torch.distributed as dist
from tqdm import tqdm

from omnirseg.config import load_config
from omnirseg.data import OmniRSegDataset, build_dataloader
from omnirseg.metrics import mask_metric_sums
from train import (
    DistributedEvalSampler,
    build_model,
    forward_batch,
    load_model_checkpoint,
    move_batch,
    resolve_project_path,
)


DEFAULT_TESTS = [
    {
        "name": "Text-test",
        "split_mode": "text_audio",
        "modality": "text",
        "include_visual_prompt": False,
        "use_visual_reference_bank": False,
    },
    {
        "name": "Visual-test",
        "split_mode": "visual",
        "modality": "visual",
        "include_visual_prompt": True,
        "use_visual_reference_bank": True,
    },
    {
        "name": "Audio-test",
        "split_mode": "text_audio",
        "modality": "audio",
        "include_visual_prompt": False,
        "use_visual_reference_bank": False,
    },
    {
        "name": "Omni-test",
        "split_mode": "omni",
        "modality": "omni",
        "include_visual_prompt": True,
        "use_visual_reference_bank": True,
    },
]


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate OmniRSegModel with DeRIS-style four OmniRef tests.")
    parser.add_argument("--config", default="configs/omnirseg.yaml")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--gate-mode", choices=["concat", "dynamic"], default=None)
    parser.add_argument("--tests", nargs="+", default=None, help="all, text, visual, audio, omni, or explicit test names.")
    parser.add_argument("--split", choices=["train", "val", "test"], default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--audio-source", choices=["clean", "mixed", "random", "fixed_mixed"], default=None)
    parser.add_argument("--mask-threshold", type=float, default=None)
    parser.add_argument("--mask-decode", choices=["argmax", "threshold"], default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def _norm_name(value):
    return str(value).lower().replace("-", "_").replace(" ", "_").replace("_test", "")


def select_tests(config_tests, requested):
    tests = list(config_tests or DEFAULT_TESTS)
    if not requested or any(_norm_name(item) == "all" for item in requested):
        return tests
    by_alias = {}
    for test in tests:
        aliases = {test["name"], _norm_name(test["name"]), test["modality"]}
        if test["modality"] == "omni":
            aliases.add("all_modalities")
        for alias in aliases:
            by_alias[_norm_name(alias)] = test
    selected = []
    for item in requested:
        key = _norm_name(item)
        if key not in by_alias:
            raise ValueError(f"Unknown test '{item}'. Available: all, text, visual, audio, omni")
        test = by_alias[key]
        if test not in selected:
            selected.append(test)
    return selected


def resolve_checkpoint(cfg, args):
    eval_cfg = cfg.get("eval", {})
    candidates = [args.checkpoint, eval_cfg.get("checkpoint")]
    train_output = cfg.get("train", {}).get("output_dir", "checkpoints/omnirseg")
    candidates.extend([str(Path(train_output) / "best.pth"), str(Path(train_output) / "last.pth")])
    checked = []
    for candidate in candidates:
        if not candidate:
            continue
        path = Path(resolve_project_path(candidate))
        checked.append(str(path))
        if path.exists():
            return str(path)
    raise FileNotFoundError("No checkpoint found. Checked: " + ", ".join(checked))


def distributed_enabled():
    return "RANK" in os.environ and "WORLD_SIZE" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1


def init_distributed():
    if not distributed_enabled():
        return False, 0, 1, 0, torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not torch.cuda.is_available():
        raise RuntimeError("Distributed evaluation requires CUDA.")
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="nccl", init_method="env://")
    return True, dist.get_rank(), dist.get_world_size(), local_rank, torch.device("cuda", local_rank)


def cleanup_distributed(is_distributed):
    if is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def is_main_process(rank):
    return rank == 0


def reduce_eval_sums(values, device, is_distributed):
    tensor = torch.tensor(values, device=device, dtype=torch.float64)
    if is_distributed:
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return tensor.cpu().tolist()


def build_eval_loader(cfg, test_cfg, split, batch_size, workers, audio_source, is_distributed=False, rank=0, world_size=1, audio_source_override=None):
    data_cfg = cfg["data"]
    dataset = OmniRSegDataset(
        data_root=data_cfg["data_root"],
        refsfile=data_cfg.get("refsfile"),
        instancesfile=data_cfg.get("instancesfile"),
        visual_reference_bank=data_cfg.get("visual_reference_bank"),
        split_indices_file=data_cfg.get("split_indices_file"),
        split=split,
        split_mode=test_cfg["split_mode"],
        image_size=data_cfg.get("image_size", 896),
        max_tokens=data_cfg.get("max_tokens", 50),
        tokenizer_path=resolve_project_path(cfg["model"]["text_model_path"]),
        audio_source=audio_source_override or test_cfg.get("audio_source", audio_source),
        mixed_audio_prob=data_cfg.get("mixed_audio_prob", 0.5),
        audio_noise_manifest=resolve_project_path(data_cfg.get("audio_noise_manifest")),
        include_visual_prompt=test_cfg.get("include_visual_prompt", test_cfg["modality"] in {"visual", "omni"}),
        use_visual_reference_bank=test_cfg.get("use_visual_reference_bank", test_cfg["modality"] in {"visual", "omni"}),
        visual_prompt_types=data_cfg.get("visual_prompt_types", "all"),
        visual_prompt_crop=data_cfg.get("visual_prompt_crop"),
        modality=test_cfg["modality"],
        include_negative_samples=test_cfg.get(
            "include_negative_samples",
            data_cfg.get(f"include_negative_{split}", data_cfg.get("include_negative_samples", True)),
        ),
        deterministic_eval_text=data_cfg.get("deterministic_eval_text", True),
    )
    sampler = DistributedEvalSampler(dataset, rank, world_size) if is_distributed else None
    return build_dataloader(dataset, batch_size=batch_size, workers=workers, shuffle=False, sampler=sampler)


@torch.no_grad()
def evaluate_one(model, loader, device, modality, mask_threshold, mask_decode, is_distributed=False, rank=0):
    model.eval()
    miou_sum = 0.0
    inter_sum = 0.0
    union_sum = 0.0
    sample_count = 0
    total_count = 0
    for batch in tqdm(loader, desc=modality, dynamic_ncols=True, disable=not is_main_process(rank)):
        batch = move_batch(batch, device)
        out = forward_batch(model, batch, modality)
        batch_miou_sum, batch_inter_sum, batch_union_sum, batch_count = mask_metric_sums(
            out["logits"], batch["mask"], threshold=mask_threshold, decode=mask_decode
        )
        miou_sum += batch_miou_sum
        inter_sum += batch_inter_sum
        union_sum += batch_union_sum
        sample_count += batch_count
        total_count += int(batch["mask"].shape[0])
    miou_sum, inter_sum, union_sum, sample_count, total_count = reduce_eval_sums(
        [miou_sum, inter_sum, union_sum, sample_count, total_count], device, is_distributed
    )
    miou = 100.0 * miou_sum / sample_count if sample_count > 0 else 0.0
    oiou = 100.0 * inter_sum / union_sum if union_sum > 0 else 0.0
    return {"mIoU": miou, "oIoU": oiou, "samples": int(total_count), "samples_counted": int(sample_count)}


def write_results(results, output_dir, checkpoint, config_path, split, mask_threshold, mask_decode):
    output_dir = Path(resolve_project_path(output_dir))
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"omni_eval_{Path(checkpoint).stem}.txt"
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("dataset: OmniRSeg-70K\n")
        f.write(f"config: {config_path}\n")
        f.write(f"checkpoint: {checkpoint}\n")
        f.write(f"split: {split}\n")
        f.write(f"mask_decode: {mask_decode}\n")
        f.write(f"mask_threshold: {mask_threshold}\n")
        for row in results:
            f.write(f"{row['name']}_audio_source: {row['audio_source']}\n")
        f.write("\n")
        f.write("test\tmIoU\toIoU\n")
        for row in results:
            f.write(f"{row['name']}\t{row['mIoU']:.2f}\t{row['oIoU']:.2f}\n")
    return output_path


def main():
    args = parse_args()
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    is_distributed, rank, world_size, local_rank, device = init_distributed()
    try:
        cfg_path = resolve_project_path(args.config)
        cfg = load_config(cfg_path)
        eval_cfg = cfg.get("eval", {})
        gate_mode = args.gate_mode or cfg["model"].get("gate_mode", "dynamic")
        cfg["model"]["gate_mode"] = gate_mode
        split = args.split or eval_cfg.get("split", "test")
        batch_size = args.batch_size or eval_cfg.get("batch_size", cfg.get("train", {}).get("batch_size", 2))
        workers = args.workers if args.workers is not None else eval_cfg.get("workers", cfg.get("train", {}).get("workers", 4))
        data_cfg = cfg.get("data", {})
        audio_source = (
            args.audio_source
            or eval_cfg.get("audio_source")
            or data_cfg.get(f"{split}_audio_source")
            or data_cfg.get("test_audio_source")
            or data_cfg.get("audio_source", "clean")
        )
        mask_decode = args.mask_decode or eval_cfg.get("mask_decode", "argmax")
        mask_threshold = args.mask_threshold if args.mask_threshold is not None else eval_cfg.get("mask_threshold", 0.5)
        output_dir = args.output_dir or eval_cfg.get("output_dir", "eval_results")
        checkpoint = resolve_checkpoint(cfg, args)

        if args.device and not is_distributed:
            device = torch.device(args.device)
        model = build_model(cfg, gate_mode).to(device)
        load_model_checkpoint(model, checkpoint, device=device, modality="omni")

        results = []
        for test_cfg in select_tests(eval_cfg.get("tests"), args.tests):
            loader = build_eval_loader(
                cfg, test_cfg, split, batch_size, workers, audio_source,
                is_distributed=is_distributed, rank=rank, world_size=world_size,
                audio_source_override=args.audio_source,
            )
            stats = evaluate_one(
                model, loader, device, test_cfg["modality"], mask_threshold, mask_decode,
                is_distributed=is_distributed, rank=rank
            )
            row = {"name": test_cfg["name"], "audio_source": loader.dataset.audio_source, **stats}
            results.append(row)
            if is_main_process(rank):
                print(f"{row['name']}: mIoU={row['mIoU']:.2f}, oIoU={row['oIoU']:.2f}")

        if is_main_process(rank):
            output_path = write_results(results, output_dir, checkpoint, cfg_path, split, mask_threshold, mask_decode)
            print(f"saved: {output_path}")
    finally:
        cleanup_distributed(is_distributed)


if __name__ == "__main__":
    main()
