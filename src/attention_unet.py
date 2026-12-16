
import torch
import torch.nn as nn
import torch.nn.functional as F

from attention_gate import AttentionGate


class ConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),

            nn.Conv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x):
        return self.block(x)


class AttentionUNet(nn.Module):
    """
    Four-level Attention U-Net.

    Input:
        B x 3 x H x W

    Output:
        B x 1 x H x W raw segmentation logits

    H and W should be divisible by 16.
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        base_channels=32
    ):
        super().__init__()

        b = base_channels

        # Encoder
        self.enc1 = ConvBlock(in_channels, b)
        self.enc2 = ConvBlock(b, b * 2)
        self.enc3 = ConvBlock(b * 2, b * 4)
        self.enc4 = ConvBlock(b * 4, b * 8)

        self.pool = nn.MaxPool2d(2)

        # Bottleneck
        self.bottleneck = ConvBlock(b * 8, b * 16)

        # Decoder upsampling
        self.up4 = nn.ConvTranspose2d(
            b * 16, b * 8, kernel_size=2, stride=2
        )
        self.up3 = nn.ConvTranspose2d(
            b * 8, b * 4, kernel_size=2, stride=2
        )
        self.up2 = nn.ConvTranspose2d(
            b * 4, b * 2, kernel_size=2, stride=2
        )
        self.up1 = nn.ConvTranspose2d(
            b * 2, b, kernel_size=2, stride=2
        )

        # Attention gates
        self.ag4 = AttentionGate(b * 8, b * 8)
        self.ag3 = AttentionGate(b * 4, b * 4)
        self.ag2 = AttentionGate(b * 2, b * 2)
        self.ag1 = AttentionGate(b, b)

        # Decoder convolution blocks
        self.dec4 = ConvBlock(b * 16, b * 8)
        self.dec3 = ConvBlock(b * 8, b * 4)
        self.dec2 = ConvBlock(b * 4, b * 2)
        self.dec1 = ConvBlock(b * 2, b)

        # Output projection
        self.output_conv = nn.Conv2d(
            b, out_channels, kernel_size=1
        )

    def forward(self, x, return_attention=False):

        # Encoder path
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))

        # Bottleneck
        bottleneck = self.bottleneck(self.pool(e4))

        # Decoder stage 4
        u4 = self.up4(bottleneck)
        a4, alpha4 = self.ag4(
            e4, u4, return_attention=True
        )
        d4 = self.dec4(torch.cat([a4, u4], dim=1))

        # Decoder stage 3
        u3 = self.up3(d4)
        a3, alpha3 = self.ag3(
            e3, u3, return_attention=True
        )
        d3 = self.dec3(torch.cat([a3, u3], dim=1))

        # Decoder stage 2
        u2 = self.up2(d3)
        a2, alpha2 = self.ag2(
            e2, u2, return_attention=True
        )
        d2 = self.dec2(torch.cat([a2, u2], dim=1))

        # Decoder stage 1
        u1 = self.up1(d2)
        a1, alpha1 = self.ag1(
            e1, u1, return_attention=True
        )
        d1 = self.dec1(torch.cat([a1, u1], dim=1))

        logits = self.output_conv(d1)

        if return_attention:
            attention_maps = {
                "AG4": alpha4,
                "AG3": alpha3,
                "AG2": alpha2,
                "AG1": alpha1
            }
            return logits, attention_maps

        return logits
