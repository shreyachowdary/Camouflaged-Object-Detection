"""U-Net style encoder-decoder for Camouflaged Object Detection."""

import torch
import torch.nn as nn
from torchvision import models


class DoubleConv(nn.Module):
    """Two conv layers with BN and ReLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class UpBlock(nn.Module):
    """Upsample and concatenate with skip connection."""

    def __init__(self, x_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(x_ch, x_ch // 2, 2, stride=2)
        self.conv = DoubleConv(x_ch // 2 + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        diff_h = skip.shape[2] - x.shape[2]
        diff_w = skip.shape[3] - x.shape[3]
        x = nn.functional.pad(x, (diff_w // 2, diff_w - diff_w // 2, diff_h // 2, diff_h - diff_h // 2))
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


class CODUNet(nn.Module):
    """
    U-Net with ResNet backbone for Camouflaged Object Detection.
    """

    def __init__(
        self,
        backbone: str = "resnet50",
        pretrained: bool = True,
        num_classes: int = 1,
    ):
        super().__init__()
        self.num_classes = num_classes

        if backbone == "resnet50":
            encoder = models.resnet50(pretrained=pretrained)
        elif backbone == "resnet34":
            encoder = models.resnet34(pretrained=pretrained)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.encoder = encoder
        self.enc1 = nn.Sequential(encoder.conv1, encoder.bn1, encoder.relu, encoder.maxpool)
        self.enc2 = encoder.layer1
        self.enc3 = encoder.layer2
        self.enc4 = encoder.layer3
        self.enc5 = encoder.layer4

        enc_channels = [64, 256, 512, 1024, 2048] if "50" in backbone else [64, 64, 128, 256, 512]

        self.up1 = UpBlock(enc_channels[4], enc_channels[3], 256)
        self.up2 = UpBlock(256, enc_channels[2], 128)
        self.up3 = UpBlock(128, enc_channels[1], 64)
        self.up4 = UpBlock(64, enc_channels[0], 32)

        self.conv_out = nn.Conv2d(32, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        e4 = self.enc4(e3)
        e5 = self.enc5(e4)

        d1 = self.up1(e5, e4)
        d2 = self.up2(d1, e3)
        d3 = self.up3(d2, e2)
        d4 = self.up4(d3, e1)

        out = self.conv_out(d4)
        if out.shape[2:] != x.shape[2:]:
            out = nn.functional.interpolate(out, size=x.shape[2:], mode="bilinear", align_corners=False)
        return torch.sigmoid(out)
