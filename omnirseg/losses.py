import torch
from torch.nn import functional as F


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1e-6, reduction: str = "sum"):
    num_classes = logits.shape[1]
    prob = logits.softmax(dim=1)
    target_one_hot = F.one_hot(target.long(), num_classes=num_classes).permute(0, 3, 1, 2).to(prob.dtype)
    sum_dims = tuple(range(2, prob.ndim))
    intersection = (prob * target_one_hot).sum(dim=sum_dims)
    union = prob.sum(dim=sum_dims) + target_one_hot.sum(dim=sum_dims)
    loss = 1.0 - (2.0 * intersection + eps) / (union + eps)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    if reduction == "none":
        return loss
    raise ValueError(f"Unsupported dice reduction: {reduction}")


def segmentation_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    ce_weight: float = 0.9,
    dice_weight: float = 0.1,
    class_weights=None,
    dice_reduction: str = "sum",
):
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, dtype=logits.dtype, device=logits.device)
    ce = F.cross_entropy(logits, target.long(), weight=weight)
    dice = dice_loss(logits, target, reduction=dice_reduction)
    return ce_weight * ce + dice_weight * dice, {"loss_ce": ce.detach(), "loss_dice": dice.detach()}


def segmentation_loss_per_sample(
    logits: torch.Tensor,
    target: torch.Tensor,
    ce_weight: float = 0.9,
    dice_weight: float = 0.1,
    class_weights=None,
):
    """Return one segmentation objective per sample for masked GDL auxiliaries."""
    weight = None
    if class_weights is not None:
        weight = torch.as_tensor(class_weights, dtype=logits.dtype, device=logits.device)
    ce = F.cross_entropy(logits, target.long(), weight=weight, reduction="none").mean(dim=(1, 2))
    dice = dice_loss(logits, target, reduction="none").mean(dim=1)
    return ce_weight * ce + dice_weight * dice


@torch.no_grad()
def batch_iou(logits: torch.Tensor, target: torch.Tensor):
    pred = logits.argmax(dim=1).bool()
    target = target.bool()
    inter = (pred & target).flatten(1).sum(dim=1)
    union = (pred | target).flatten(1).sum(dim=1)
    return torch.where(union > 0, inter.float() / union.float(), torch.zeros_like(union, dtype=torch.float32))
