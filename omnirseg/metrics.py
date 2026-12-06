from __future__ import annotations

import torch


def mask_metric_sums(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5, decode: str = "argmax"):
    """Return full-sample mIoU/oIoU accumulators.

    Empty-target samples are included: if both prediction and target are empty,
    their sample IoU is 1; if target is empty but prediction is non-empty,
    their sample IoU is 0. For oIoU, true-empty samples contribute a
    synthetic 1/1 intersection/union, while empty-target false positives keep
    their predicted-mask union.
    """
    if decode == "argmax":
        pred = logits.argmax(dim=1).bool()
    elif decode == "threshold":
        prob = logits.softmax(dim=1)[:, 1]
        pred = prob > threshold
    else:
        raise ValueError(f"Unsupported mask decode mode: {decode}")
    target = target.bool()
    pred_flat = pred.flatten(1)
    target_flat = target.flatten(1)

    inter = (pred_flat & target_flat).sum(dim=1).float()
    union = (pred_flat | target_flat).sum(dim=1).float()
    pred_has_mask = pred_flat.any(dim=1)
    target_has_mask = target_flat.any(dim=1)
    both_empty = ~pred_has_mask & ~target_has_mask
    sample_iou = torch.where(union > 0, inter / union.clamp_min(1.0), torch.zeros_like(union))
    sample_iou = torch.where(both_empty, torch.ones_like(sample_iou), sample_iou)

    oiou_inter = inter.clone()
    oiou_union = union.clone()
    oiou_inter = torch.where(both_empty, torch.ones_like(oiou_inter), oiou_inter)
    oiou_union = torch.where(both_empty, torch.ones_like(oiou_union), oiou_union)

    count = int(target.shape[0])
    miou_sum = float(sample_iou.sum().item())
    inter_sum = float(oiou_inter.sum().item())
    union_sum = float(oiou_union.sum().item())
    return miou_sum, inter_sum, union_sum, count
