"""ResNet backbone"""

from __future__ import annotations

from typing import Callable, List, Optional, Sequence, Type, Union

import torch
import torch.nn as nn
from torch import Tensor
from torchvision.models import get_model_weights


def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(
        in_planes,
        out_planes,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    """Two 3x3 convolutions. Used by ResNet-18 / ResNet-34."""

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class Bottleneck(nn.Module):
    """1x1 -> 3x3 -> 1x1. Used by ResNet-50 / 101 / 152.

    Stride is on the 3x3 (ResNet V1.5).
    """

    expansion: int = 4

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1 = conv1x1(inplanes, planes)
        self.bn1 = norm_layer(planes)
        self.conv2 = conv3x3(planes, planes, stride)
        self.bn2 = norm_layer(planes)
        self.conv3 = conv1x1(planes, planes * self.expansion)
        self.bn3 = norm_layer(planes * self.expansion)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out = out + identity
        out = self.relu(out)
        return out

BlockType = Type[Union[BasicBlock, Bottleneck]]

class ResNet(nn.Module):
    """Stem + 4 residual stages. Optionally ends with avg-pool + FC."""

    def __init__(
        self,
        block: BlockType,
        layers: Sequence[int],
        in_channels: int = 3,
        include_head: bool = False,
        num_classes: Optional[int] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if include_head and num_classes is None:
            raise ValueError("num_classes is required when include_head=True")
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.include_head = include_head

        self.inplanes = 64

        self.conv1 = nn.Conv2d(
            in_channels, self.inplanes, kernel_size=7, stride=2, padding=3, bias=False
        )
        self.bn1 = norm_layer(self.inplanes)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64, layers[0], stride=1)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)

        self.out_channels = [
            64 * block.expansion,
            128 * block.expansion,
            256 * block.expansion,
            512 * block.expansion,
        ]

        if include_head:
            assert num_classes is not None
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512 * block.expansion, num_classes)

        self._init_weights()

    def _make_layer(
        self,
        block: BlockType,
        planes: int,
        blocks: int,
        stride: int = 1,
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        downsample = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                norm_layer(planes * block.expansion),
            )

        layers: List[nn.Module] = [
            block(
                self.inplanes,
                planes,
                stride=stride,
                downsample=downsample,
                norm_layer=norm_layer,
            )
        ]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer))
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward_stem(self, x: Tensor) -> Tensor:
        """conv1 + bn + relu. Output is at 1/2 resolution."""
        return self.relu(self.bn1(self.conv1(x)))

    def forward_layer(self, i: int, x: Tensor) -> Tensor:
        """Run residual stage `i` (1..4). Stage 1 applies the max-pool first."""
        if i == 1:
            x = self.maxpool(x)
        return getattr(self, f"layer{i}")(x)

    def forward(self, x: Tensor) -> Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        if not self.include_head:
            return x

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


_VARIANTS: dict[str, tuple[BlockType, list[int]]] = {
    "resnet18": (BasicBlock, [2, 2, 2, 2]),
    "resnet34": (BasicBlock, [3, 4, 6, 3]),
    "resnet50": (Bottleneck, [3, 4, 6, 3]),
}


def build_resnet(
    name: str,
    in_channels: int = 3,
    include_head: bool = False,
    num_classes: Optional[int] = None,
    norm_layer: Optional[Callable[..., nn.Module]] = None,
) -> ResNet:
    """Build a named ResNet variant (resnet18, resnet34, resnet50)."""
    key = name.lower().replace("-", "").replace("_", "")
    if key not in _VARIANTS:
        raise ValueError(
            f"Unknown ResNet variant '{name}'. "
            f"Choose from: {', '.join(_VARIANTS)}"
        )
    block, layers = _VARIANTS[key]
    return ResNet(
        block,
        layers,
        in_channels=in_channels,
        include_head=include_head,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )


def resnet18(in_channels: int = 3, **kwargs) -> ResNet:
    return build_resnet("resnet18", in_channels=in_channels, **kwargs)


def resnet34(in_channels: int = 3, **kwargs) -> ResNet:
    return build_resnet("resnet34", in_channels=in_channels, **kwargs)


def resnet50(in_channels: int = 3, **kwargs) -> ResNet:
    return build_resnet("resnet50", in_channels=in_channels, **kwargs)


def load_imagenet_weights(model: ResNet, name: str) -> None:
    """Load torchvision's ImageNet weights into `model` (no fc layer)."""
    key = name.lower().replace("-", "").replace("_", "")
    state = get_model_weights(key).DEFAULT.get_state_dict(progress=True)
    state = {k: v for k, v in state.items() if not k.startswith("fc.")}

    # conv1 was trained on 3 channels. For another channel count, collapse
    # the 3 input kernels into their mean and repeat it.
    n = model.conv1.in_channels
    if n != 3:
        w = state["conv1.weight"]                      # (64, 3, 7, 7)
        state["conv1.weight"] = w.mean(dim=1, keepdim=True).repeat(1, n, 1, 1) * 3 / n

    model.load_state_dict(state)


class RedNetEncoder(nn.Module):
    """Two ResNet branches (RGB + depth). Depth features are added into
    the RGB branch after the stem and after every residual stage."""

    def __init__(
        self,
        name: str = "resnet50",
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.rgb = build_resnet(name, in_channels=3, norm_layer=norm_layer)
        self.depth = build_resnet(name, in_channels=1, norm_layer=norm_layer)
        self.out_channels = [64] + self.rgb.out_channels
        if pretrained:
            load_imagenet_weights(self.rgb, name)
            load_imagenet_weights(self.depth, name)

    def forward(self, rgb: Tensor, depth: Tensor) -> List[Tensor]:
        r = self.rgb.forward_stem(rgb)
        d = self.depth.forward_stem(depth)
        r = r + d                          # fuse after the stem
        skip0 = r

        r = self.rgb.forward_layer(1, r)
        d = self.depth.forward_layer(1, d)
        r = r + d                          # fuse after layer1
        skip1 = r

        r = self.rgb.forward_layer(2, r)
        d = self.depth.forward_layer(2, d)
        r = r + d                          # fuse after layer2
        skip2 = r

        r = self.rgb.forward_layer(3, r)
        d = self.depth.forward_layer(3, d)
        r = r + d                          # fuse after layer3
        skip3 = r

        r = self.rgb.forward_layer(4, r)
        d = self.depth.forward_layer(4, d)
        r = r + d                          # fuse after layer4
        skip4 = r

        return [skip0, skip1, skip2, skip3, skip4]
