import math

import torch
from torch import nn
from torch.nn import functional as F


def trunc_normal_(tensor, mean=0.0, std=1.0, a=-2.0, b=2.0):
    with torch.no_grad():
        def norm_cdf(x):
            return (1.0 + math.erf(x / math.sqrt(2.0))) / 2.0

        low = norm_cdf((a - mean) / std)
        high = norm_cdf((b - mean) / std)
        tensor.uniform_(2 * low - 1, 2 * high - 1)
        tensor.erfinv_()
        tensor.mul_(std * math.sqrt(2.0))
        tensor.add_(mean)
        tensor.clamp_(min=a, max=b)
        return tensor


class LayerNormProxy(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class RountingFunction(nn.Module):
    def __init__(self, in_channels, kernel_number, dropout_rate=0.2, proportion=40.0):
        super().__init__()
        self.dwc = nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False)
        self.norm = LayerNormProxy(in_channels)
        self.relu = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout1 = nn.Dropout(dropout_rate)
        self.fc_alpha = nn.Linear(in_channels, kernel_number, bias=True)
        self.dropout2 = nn.Dropout(dropout_rate)
        self.fc_theta = nn.Linear(in_channels, kernel_number, bias=False)
        self.act_func = nn.Softsign()
        self.proportion = proportion / 180.0 * math.pi
        trunc_normal_(self.dwc.weight, std=0.02)
        trunc_normal_(self.fc_alpha.weight, std=0.02)
        trunc_normal_(self.fc_theta.weight, std=0.02)

    def forward(self, x):
        x = self.relu(self.norm(self.dwc(x)))
        x = self.avg_pool(x).flatten(1)
        alphas = torch.sigmoid(self.fc_alpha(self.dropout1(x)))
        angles = self.act_func(self.fc_theta(self.dropout2(x))) * self.proportion
        return alphas, angles


def _get_rotation_matrix(thetas):
    bs, groups = thetas.shape
    device = thetas.device
    thetas = thetas.reshape(-1)
    x = torch.cos(thetas).view(1, 1, -1)
    y = torch.sin(thetas).view(1, 1, -1)
    a = x - y
    b = x * y
    c = x + y
    z1 = lambda n: torch.zeros(1, n, bs * groups, device=device)
    one = torch.ones(1, 1, bs * groups, device=device)
    pos = torch.cat(
        [
            torch.cat((a, 1 - a, z1(7)), dim=1),
            torch.cat((z1(1), x - b, b, z1(1), 1 - c + b, y - b, z1(3)), dim=1),
            torch.cat((z1(2), a, z1(2), 1 - a, z1(3)), dim=1),
            torch.cat((b, y - b, z1(1), x - b, 1 - c + b, z1(4)), dim=1),
            torch.cat((z1(4), one, z1(4)), dim=1),
            torch.cat((z1(4), 1 - c + b, x - b, z1(1), y - b, b), dim=1),
            torch.cat((z1(3), 1 - a, z1(2), a, z1(2)), dim=1),
            torch.cat((z1(3), y - b, 1 - c + b, z1(1), b, x - b, z1(1)), dim=1),
            torch.cat((z1(7), 1 - a, a), dim=1),
        ],
        dim=0,
    )
    neg = torch.cat(
        [
            torch.cat((c, z1(2), 1 - c, z1(5)), dim=1),
            torch.cat((-b, x + b, z1(1), b - y, 1 - a - b, z1(4)), dim=1),
            torch.cat((z1(1), 1 - c, c, z1(6)), dim=1),
            torch.cat((z1(3), x + b, 1 - a - b, z1(1), -b, b - y, z1(1)), dim=1),
            torch.cat((z1(4), one, z1(4)), dim=1),
            torch.cat((z1(1), b - y, -b, z1(1), 1 - a - b, x + b, z1(3)), dim=1),
            torch.cat((z1(6), c, 1 - c, z1(1)), dim=1),
            torch.cat((z1(4), 1 - a - b, b - y, z1(1), x + b, -b), dim=1),
            torch.cat((z1(5), 1 - c, z1(2), c), dim=1),
        ],
        dim=0,
    )
    mask = (thetas >= 0).view(1, 1, -1).float()
    rot_mat = (mask * pos + (1 - mask) * neg).permute(2, 0, 1)
    return rot_mat.reshape(bs, groups, rot_mat.shape[1], rot_mat.shape[2])


def batch_rotate_multiweight(weights, lambdas, thetas):
    batch_size = thetas.shape[0]
    kernel_number = thetas.shape[1]
    kernel_size = weights.shape[-1]
    _, out_channels, in_channels, _, _ = weights.shape
    rotation_matrix = _get_rotation_matrix(thetas) * lambdas.unsqueeze(2).unsqueeze(3)
    rotation_matrix = rotation_matrix.permute(0, 2, 1, 3).reshape(
        batch_size * kernel_size * kernel_size, kernel_number * kernel_size * kernel_size
    )
    weights = weights.permute(0, 3, 4, 1, 2).contiguous().view(
        kernel_number * kernel_size * kernel_size, out_channels * in_channels
    )
    weights = torch.mm(rotation_matrix, weights)
    weights = weights.view(batch_size, kernel_size, kernel_size, out_channels, in_channels).permute(0, 3, 4, 1, 2)
    return weights.reshape(batch_size * out_channels, in_channels, kernel_size, kernel_size)


class AdaptiveRotatedConv2d(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        kernel_size,
        stride=1,
        padding=1,
        dilation=1,
        groups=1,
        bias=False,
        kernel_number=1,
        rounting_func=None,
        rotate_func=batch_rotate_multiweight,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.rounting_func = rounting_func
        self.rotate_func = rotate_func
        self.weight = nn.Parameter(torch.empty(kernel_number, out_channels, in_channels // groups, kernel_size, kernel_size))
        nn.init.kaiming_normal_(self.weight, mode="fan_out", nonlinearity="relu")

    def forward(self, x):
        alphas, angles = self.rounting_func(x)
        rotated_weight = self.rotate_func(self.weight, alphas, angles)
        batch_size, channels, height, width = x.shape
        x = x.reshape(1, batch_size * channels, height, width)
        out = F.conv2d(x, rotated_weight, None, self.stride, self.padding, self.dilation, self.groups * batch_size)
        return out.reshape(batch_size, self.out_channels, *out.shape[2:])
