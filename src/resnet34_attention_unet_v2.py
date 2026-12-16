
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models
from attention_gate import AttentionGate


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):
        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, 2, stride=2
        )

        self.conv = nn.Sequential(
            nn.Conv2d(
                out_channels + skip_channels,
                out_channels, 3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),

            nn.Conv2d(
                out_channels, out_channels,
                3, padding=1, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False)
        )

    def forward(self, x, skip):

        x = self.up(x)

        if x.shape[2:] != skip.shape[2:]:
            x = F.interpolate(
                x,
                size=skip.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        return self.conv(torch.cat([x, skip], dim=1))


class ResNet34AttentionUNet(nn.Module):

    def __init__(self, in_channels=3, out_channels=1):

        super().__init__()

        if in_channels != 3:
            raise ValueError("Expected RGB input with 3 channels.")

        # No pretrained weights loaded.
        backbone = models.resnet34(weights=None)

        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4

        # Explicit gating-channel projections.
        self.gate_proj4 = nn.Conv2d(512, 256, 1)
        self.gate_proj3 = nn.Conv2d(256, 128, 1)
        self.gate_proj2 = nn.Conv2d(128, 64, 1)
        self.gate_proj1 = nn.Conv2d(64, 64, 1)

        # Attention Gates.
        self.ag4 = AttentionGate(256, 256)
        self.ag3 = AttentionGate(128, 128)
        self.ag2 = AttentionGate(64, 64)
        self.ag1 = AttentionGate(64, 64)

        # Decoder.
        self.dec4 = DecoderBlock(512, 256, 256)
        self.dec3 = DecoderBlock(256, 128, 128)
        self.dec2 = DecoderBlock(128, 64, 64)
        self.dec1 = DecoderBlock(64, 64, 64)

        self.final_up = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 2, stride=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=False)
        )

        self.output_conv = nn.Conv2d(32, out_channels, 1)

    def forward(self, x, return_attention=False):

        input_size = x.shape[2:]

        # ResNet34 encoder.
        stem = self.relu(self.bn1(self.conv1(x)))

        e1 = self.layer1(self.maxpool(stem))
        e2 = self.layer2(e1)
        e3 = self.layer3(e2)
        e4 = self.layer4(e3)

        # AG4: 512 -> 256 gating projection.
        g4 = self.gate_proj4(e4)

        skip4, alpha4 = self.ag4(
            e3, g4, return_attention=True
        )

        d4 = self.dec4(e4, skip4)

        # AG3: 256 -> 128 gating projection.
        g3 = self.gate_proj3(d4)

        skip3, alpha3 = self.ag3(
            e2, g3, return_attention=True
        )

        d3 = self.dec3(d4, skip3)

        # AG2: 128 -> 64 gating projection.
        g2 = self.gate_proj2(d3)

        skip2, alpha2 = self.ag2(
            e1, g2, return_attention=True
        )

        d2 = self.dec2(d3, skip2)

        # AG1: 64 -> 64 gating projection.
        g1 = self.gate_proj1(d2)

        skip1, alpha1 = self.ag1(
            stem, g1, return_attention=True
        )

        d1 = self.dec1(d2, skip1)

        # Final segmentation logits.
        output = self.final_up(d1)
        output = self.output_conv(output)

        if output.shape[2:] != input_size:
            output = F.interpolate(
                output,
                size=input_size,
                mode="bilinear",
                align_corners=False
            )

        if return_attention:
            return output, {
                "AG4": alpha4,
                "AG3": alpha3,
                "AG2": alpha2,
                "AG1": alpha1
            }

        return output
