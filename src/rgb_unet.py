
"""Lightweight U-Net for RGB semantic segmentation."""

import torch
import torch.nn as nn


class DoubleConv(nn.Module):
    """Two convolutional layers with normalization."""

    def __init__(self, in_channels, out_channels):

        super().__init__()

        self.block = nn.Sequential(

            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=True)
        )

    def forward(self, x):

        return self.block(x)


class LightweightUNet(nn.Module):
    """Compact encoder-decoder segmentation network."""

    def __init__(
        self,
        in_channels=3,
        num_classes=7,
        base_channels=16
    ):

        super().__init__()

        c = base_channels

        self.encoder1 = DoubleConv(
            in_channels, c
        )

        self.encoder2 = DoubleConv(
            c, c * 2
        )

        self.encoder3 = DoubleConv(
            c * 2, c * 4
        )

        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.bottleneck = DoubleConv(
            c * 4, c * 8
        )

        self.up3 = nn.ConvTranspose2d(
            c * 8,
            c * 4,
            kernel_size=2,
            stride=2
        )

        self.decoder3 = DoubleConv(
            c * 8, c * 4
        )

        self.up2 = nn.ConvTranspose2d(
            c * 4,
            c * 2,
            kernel_size=2,
            stride=2
        )

        self.decoder2 = DoubleConv(
            c * 4, c * 2
        )

        self.up1 = nn.ConvTranspose2d(
            c * 2,
            c,
            kernel_size=2,
            stride=2
        )

        self.decoder1 = DoubleConv(
            c * 2, c
        )

        self.output = nn.Conv2d(
            c,
            num_classes,
            kernel_size=1
        )

    def forward(self, x):

        e1 = self.encoder1(x)

        e2 = self.encoder2(
            self.pool(e1)
        )

        e3 = self.encoder3(
            self.pool(e2)
        )

        b = self.bottleneck(
            self.pool(e3)
        )

        d3 = self.up3(b)

        d3 = self.decoder3(
            torch.cat([d3, e3], dim=1)
        )

        d2 = self.up2(d3)

        d2 = self.decoder2(
            torch.cat([d2, e2], dim=1)
        )

        d1 = self.up1(d2)

        d1 = self.decoder1(
            torch.cat([d1, e1], dim=1)
        )

        return self.output(d1)


def count_parameters(model):
    """Count trainable model parameters."""

    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
