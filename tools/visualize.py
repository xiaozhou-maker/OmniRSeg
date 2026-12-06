import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from _common import COMBINATIONS, common_loader, forward_prompts, move_batch, prepare
from omnirseg.data.omnirseg import collate_omniref, IMAGENET_MEAN, IMAGENET_STD

def main():
    p = argparse.ArgumentParser(description="Visualize a prediction for an eligible benchmark sample.")
    p.add_argument("--config", default="configs/omnirseg.yaml")
    p.add_argument("--checkpoint", default="weights/best.pth")
    p.add_argument("--prompts", choices=list(COMBINATIONS), default="T+A+V")
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--output", default="outputs/visualization")
    a = p.parse_args()
    device = torch.device(a.device)
    cfg, model = prepare(a.config, a.checkpoint, device)
    dataset = common_loader(cfg,"test",1,0,cfg["data"].get("test_audio_source","clean")).dataset
    if not 0 <= a.index < len(dataset):
        p.error("--index is outside the eligible test subset")
    item = dataset[a.index]
    batch = move_batch(collate_omniref([item]), device)
    with torch.inference_mode():
        pred = forward_prompts(model,batch,a.prompts)["logits"].argmax(1)[0].cpu().numpy().astype(bool)
    image = ((item["image"]*IMAGENET_STD+IMAGENET_MEAN).clamp(0,1).permute(1,2,0).numpy()*255).astype("uint8")
    overlay = image.copy()
    overlay[pred] = (0.55*image[pred]+0.45*np.array([255,0,0])).astype("uint8")
    out = Path(a.output)
    out.mkdir(parents=True,exist_ok=True)
    Image.fromarray(image).save(out/"image.png")
    Image.fromarray(pred.astype("uint8")*255).save(out/"prediction.png")
    Image.fromarray(overlay).save(out/"overlay.png")
    Image.fromarray(item["mask"].numpy().astype("uint8")*255).save(out/"target.png")
    (out/"prompt.json").write_text(json.dumps({"prompts":a.prompts,"sample":item["meta"]},indent=2))
    print(out.resolve())

if __name__ == "__main__":
    main()
