import argparse
import json
from pathlib import Path
import torch
from tqdm import tqdm
from _common import COMBINATIONS, common_loader, forward_prompts, move_batch, prepare
from omnirseg.metrics import mask_metric_sums

def main():
    p = argparse.ArgumentParser(description="Evaluate all seven prompt combinations on identical eligible targets.")
    p.add_argument("--config", default="configs/omnirseg.yaml")
    p.add_argument("--checkpoint", default="weights/best.pth")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--audio-source", choices=["clean", "mixed", "fixed_mixed"], default=None)
    p.add_argument("--max-samples", type=int)
    p.add_argument("--output", default="outputs/combinations.json")
    a = p.parse_args()
    device = torch.device(a.device)
    cfg, model = prepare(a.config, a.checkpoint, device)
    source = a.audio_source or cfg["data"].get("test_audio_source", "clean")
    loader = common_loader(cfg, a.split, a.batch_size, a.workers, source)
    if a.max_samples is not None:
        if a.max_samples < 1:
            p.error("--max-samples must be positive")
        from torch.utils.data import DataLoader, Subset
        from omnirseg.data.omnirseg import collate_omniref
        subset = Subset(loader.dataset, range(min(a.max_samples, len(loader.dataset))))
        loader = DataLoader(subset, batch_size=a.batch_size, num_workers=a.workers, collate_fn=collate_omniref)
    totals = {name: [0., 0., 0., 0] for name in COMBINATIONS}
    with torch.inference_mode():
        for batch in tqdm(loader):
            batch = move_batch(batch, device)
            for name in COMBINATIONS:
                out = forward_prompts(model, batch, name)
                values = mask_metric_sums(out["logits"], batch["mask"], decode="argmax")
                totals[name] = [x+y for x,y in zip(totals[name], values)]
    results = {}
    for name, (miou, intersection, union, count) in totals.items():
        results[name] = {"mIoU":100*miou/count if count else 0.,
                         "oIoU":100*intersection/union if union else 0., "samples":int(count)}
    record = {"split":a.split,"audio_source":source,"common_visual_identifiable_subset":True,
              "complete_subset":a.max_samples is None,"results":results}
    output = Path(a.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(record, indent=2))
    print(json.dumps(record, indent=2))

if __name__ == "__main__":
    main()
