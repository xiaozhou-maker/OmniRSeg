import torch
from torch import nn
from torch.nn import functional as F

from .adaptive_conv import AdaptiveRotatedConv2d, RountingFunction


class SegmentationDecoder(nn.Module):
    """SegmentationDecoder."""

    def __init__(self, c4_dims: int = 1024, factor: int = 2, num_classes: int = 2):
        super().__init__()
        hidden_size = c4_dims // factor
        c4_size = c4_dims
        c3_size = c4_dims // factor
        c2_size = c4_dims // (factor**2)
        c1_size = c4_dims // (factor**3)

        self.conv1_4 = nn.Conv2d(c4_size + c3_size, hidden_size, 3, padding=1, bias=False)
        self.conv2_4 = AdaptiveRotatedConv2d(
            hidden_size, hidden_size, 3, padding=1, rounting_func=RountingFunction(hidden_size, 1), bias=False
        )
        self.bn1_4 = nn.BatchNorm2d(hidden_size)
        self.relu1_4 = nn.ReLU()
        self.bn2_4 = nn.BatchNorm2d(hidden_size)
        self.relu2_4 = nn.ReLU()

        self.conv1_3 = nn.Conv2d(hidden_size + c2_size, hidden_size, 3, padding=1, bias=False)
        self.conv2_3 = AdaptiveRotatedConv2d(
            hidden_size, hidden_size, 3, padding=1, rounting_func=RountingFunction(hidden_size, 1), bias=False
        )
        self.bn1_3 = nn.BatchNorm2d(hidden_size)
        self.relu1_3 = nn.ReLU()
        self.bn2_3 = nn.BatchNorm2d(hidden_size)
        self.relu2_3 = nn.ReLU()

        self.conv1_2 = nn.Conv2d(hidden_size + c1_size, hidden_size, 3, padding=1, bias=False)
        self.conv2_2 = AdaptiveRotatedConv2d(
            hidden_size, hidden_size, 3, padding=1, rounting_func=RountingFunction(hidden_size, 1), bias=False
        )
        self.bn1_2 = nn.BatchNorm2d(hidden_size)
        self.relu1_2 = nn.ReLU()
        self.bn2_2 = nn.BatchNorm2d(hidden_size)
        self.relu2_2 = nn.ReLU()
        self.conv1_1 = nn.Conv2d(hidden_size, num_classes, 1)

    def forward(self, x_c4: torch.Tensor, x_c3: torch.Tensor, x_c2: torch.Tensor, x_c1: torch.Tensor) -> torch.Tensor:
        if x_c4.size(-2) < x_c3.size(-2) or x_c4.size(-1) < x_c3.size(-1):
            x_c4 = F.interpolate(x_c4, size=x_c3.shape[-2:], mode="bilinear", align_corners=True)
        x = torch.cat([x_c4, x_c3], dim=1)
        x = self.relu1_4(self.bn1_4(self.conv1_4(x)))
        x = self.relu2_4(self.bn2_4(self.conv2_4(x)))

        if x.size(-2) < x_c2.size(-2) or x.size(-1) < x_c2.size(-1):
            x = F.interpolate(x, size=x_c2.shape[-2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, x_c2], dim=1)
        x = self.relu1_3(self.bn1_3(self.conv1_3(x)))
        x = self.relu2_3(self.bn2_3(self.conv2_3(x)))

        if x.size(-2) < x_c1.size(-2) or x.size(-1) < x_c1.size(-1):
            x = F.interpolate(x, size=x_c1.shape[-2:], mode="bilinear", align_corners=True)
        x = torch.cat([x, x_c1], dim=1)
        x = self.relu1_2(self.bn1_2(self.conv1_2(x)))
        x = self.relu2_2(self.bn2_2(self.conv2_2(x)))
        return self.conv1_1(x)
