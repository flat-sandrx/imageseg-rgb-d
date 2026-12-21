"""RedNet: residual encoder-decoder for indoor RGB-D semantic segmentation."""

from __future__ import annotations

from typing import Any, Callable, List, Mapping, Optional, Sequence, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

try:
    from .resnet import build_resnet, conv1x1, conv3x3, load_imagenet_weights
except ImportError:  # flat import when `core/` is on sys.path (e.g. notebooks)
    from resnet import build_resnet, conv1x1, conv3x3, load_imagenet_weights



# Jiang et al. Table 1 shared decoder widths [stem, layer1..4].
_DECODER_CHANNELS = (64, 64, 128, 256, 512)
# Residual units per Trans1..Trans5.
_DECODER_BLOCKS = (6, 4, 3, 3, 3)
_IGNORE_INDEX = 255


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
        # Agents / stem skip: ResNet-50 only (Jiang et al. §3.1).
        self.use_agents = self.rgb.layer1[0].expansion > 1
        self.use_stem_skip = self.use_agents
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


class TransBasicBlock(nn.Module):
    """Two 3x3 residual unit used in the RedNet decoder.

    When stride != 1, the second conv and the shortcut are transposed
    convolutions that upsample by a factor of 2.
    """

    expansion: int = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        upsample: Optional[nn.Module] = None,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d

        self.conv1 = conv3x3(inplanes, inplanes)
        self.bn1 = norm_layer(inplanes)
        self.relu = nn.ReLU(inplace=True)
        if upsample is not None and stride != 1:
            self.conv2 = nn.ConvTranspose2d(
                inplanes,
                planes,
                kernel_size=3,
                stride=stride,
                padding=1,
                output_padding=1,
                bias=False,
            )
        else:
            self.conv2 = conv3x3(inplanes, planes, stride)
        self.bn2 = norm_layer(planes)
        self.upsample = upsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.upsample is not None:
            identity = self.upsample(x)

        out = out + identity
        out = self.relu(out)
        return out


class RedNetDecoder(nn.Module):
    """Residual decoder with skip fusion (Jiang et al.)."""

    def __init__(
        self,
        in_channels: Sequence[int],
        num_classes: int = 37,
        use_agents: bool = True,
        use_stem_skip: bool = True,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
    ) -> None:
        super().__init__()
        if len(in_channels) != 5:
            raise ValueError(
                f"expected 5 encoder skip channel counts, got {len(in_channels)}"
            )
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self._norm_layer = norm_layer
        self.num_classes = num_classes
        self.use_stem_skip = use_stem_skip

        c0, c1, c2, c3, c4 = _DECODER_CHANNELS
        b1, b2, b3, b4, b5 = _DECODER_BLOCKS

        self.agent0 = self._make_agent(in_channels[0], c0, use_agents)
        self.agent1 = self._make_agent(in_channels[1], c1, use_agents)
        self.agent2 = self._make_agent(in_channels[2], c2, use_agents)
        self.agent3 = self._make_agent(in_channels[3], c3, use_agents)
        self.agent4 = self._make_agent(in_channels[4], c4, use_agents)

        self.inplanes = c4
        self.deconv1 = self._make_transpose(c3, b1, stride=2)  # Trans1: 512 -> 256
        self.deconv2 = self._make_transpose(c2, b2, stride=2)  # Trans2: 256 -> 128
        self.deconv3 = self._make_transpose(c1, b3, stride=2)  # Trans3: 128 -> 64
        self.deconv4 = self._make_transpose(c0, b4, stride=2)  # Trans4: 64 -> 64
        self.final_conv = self._make_transpose(c0, b5, stride=1)  # Trans5: 64 -> 64
        self.final_deconv = nn.ConvTranspose2d(
            c0, num_classes, kernel_size=2, stride=2, padding=0, bias=True
        )

        # Pyramid side heads (train only).
        self.out5_conv = nn.Conv2d(c3, num_classes, kernel_size=1, bias=True)
        self.out4_conv = nn.Conv2d(c2, num_classes, kernel_size=1, bias=True)
        self.out3_conv = nn.Conv2d(c1, num_classes, kernel_size=1, bias=True)
        self.out2_conv = nn.Conv2d(c0, num_classes, kernel_size=1, bias=True)

        self._init_weights()

    def _make_agent(
        self, inplanes: int, planes: int, use_agents: bool
    ) -> nn.Module:
        if not use_agents:
            if inplanes != planes:
                raise ValueError(
                    f"without agents, encoder channel {inplanes} must equal "
                    f"decoder channel {planes}"
                )
            return nn.Identity()
        return nn.Sequential(
            nn.Conv2d(inplanes, planes, kernel_size=1, bias=False),
            self._norm_layer(planes),
            nn.ReLU(inplace=True),
        )

    def _make_transpose(
        self, planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        norm_layer = self._norm_layer
        upsample: Optional[nn.Module] = None
        if stride != 1:
            upsample = nn.Sequential(
                nn.ConvTranspose2d(
                    self.inplanes,
                    planes,
                    kernel_size=2,
                    stride=stride,
                    padding=0,
                    bias=False,
                ),
                norm_layer(planes),
            )
        elif self.inplanes != planes:
            upsample = nn.Sequential(
                conv1x1(self.inplanes, planes),
                norm_layer(planes),
            )

        layers: List[nn.Module] = []
        for _ in range(1, blocks):
            layers.append(
                TransBasicBlock(
                    self.inplanes, self.inplanes, norm_layer=norm_layer
                )
            )
        layers.append(
            TransBasicBlock(
                self.inplanes,
                planes,
                stride=stride,
                upsample=upsample,
                norm_layer=norm_layer,
            )
        )
        self.inplanes = planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if getattr(m, "bias", None) is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    @staticmethod
    def _fuse(x: Tensor, skip: Tensor) -> Tensor:
        """Element-wise add; align spatial size to the skip if needed."""
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return x + skip

    def forward(
        self, skips: Sequence[Tensor]
    ) -> Union[Tensor, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        if len(skips) != 5:
            raise ValueError(f"expected 5 skip tensors, got {len(skips)}")
        skip0, skip1, skip2, skip3, skip4 = skips

        x = self.deconv1(self.agent4(skip4))
        out5 = self.out5_conv(x) if self.training else None
        x = self._fuse(x, self.agent3(skip3))

        x = self.deconv2(x)
        out4 = self.out4_conv(x) if self.training else None
        x = self._fuse(x, self.agent2(skip2))

        x = self.deconv3(x)
        out3 = self.out3_conv(x) if self.training else None
        x = self._fuse(x, self.agent1(skip1))

        x = self.deconv4(x)
        out2 = self.out2_conv(x) if self.training else None
        if self.use_stem_skip:  # skipped for ResNet-34 (§3.1)
            x = self._fuse(x, self.agent0(skip0))

        x = self.final_conv(x)
        out = self.final_deconv(x)

        if self.training:
            assert out2 is not None and out3 is not None
            assert out4 is not None and out5 is not None
            return out, out2, out3, out4, out5
        return out


class RedNet(nn.Module):
    """Full RedNet: dual-branch RGB-D encoder + residual decoder."""

    def __init__(
        self,
        name: str = "resnet50",
        num_classes: int = 37,
        norm_layer: Optional[Callable[..., nn.Module]] = None,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = RedNetEncoder(
            name, norm_layer=norm_layer, pretrained=pretrained
        )
        self.decoder = RedNetDecoder(
            self.encoder.out_channels,
            num_classes=num_classes,
            use_agents=self.encoder.use_agents,
            use_stem_skip=self.encoder.use_stem_skip,
            norm_layer=norm_layer,
        )

    def forward(
        self, rgb: Tensor, depth: Tensor
    ) -> Union[Tensor, tuple[Tensor, Tensor, Tensor, Tensor, Tensor]]:
        return self.decoder(self.encoder(rgb, depth))

    def compute_loss(
        self,
        batch: Mapping[str, Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> Tensor:
        """Pyramid-supervision CE on rgb/depth/label; eval uses the final map only."""
        model_kwargs = model_kwargs or {}
        ignore_index = int(model_kwargs.get("ignore_index", _IGNORE_INDEX))
        class_weight = model_kwargs.get("class_weight")
        label = batch["label"]
        outputs = self(batch["rgb"], batch["depth"])
        if not isinstance(outputs, tuple):
            outputs = (outputs,)

        loss = label.new_zeros((), dtype=torch.float32)
        for logits in outputs:
            target = label
            if target.shape[-2:] != logits.shape[-2:]:
                target = (
                    F.interpolate(
                        target.unsqueeze(1).float(),
                        size=logits.shape[-2:],
                        mode="nearest",
                    )
                    .squeeze(1)
                    .long()
                )
            weight = None
            if class_weight is not None:
                weight = class_weight.to(device=logits.device, dtype=logits.dtype)
            loss = loss + F.cross_entropy(
                logits,
                target,
                weight=weight,
                ignore_index=ignore_index,
            )
        return loss
