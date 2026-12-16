
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models
from attention_gate import AttentionGate


class DecoderBlock(nn.Module):

    def __init__(self, in_channels, skip_channels, out_channels):

        super().__init__()

        self.up = nn.ConvTranspose2d(
            in_channels,
            out_channels,
            kernel_size=2,
            stride=2
        )

        self.conv = nn.Sequential(

            nn.Conv2d(
                out_channels + skip_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(out_channels),

            nn.ReLU(inplace=False),

            nn.Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                bias=False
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

        x = torch.cat([x, skip], dim=1)

        return self.conv(x)


class ResNet34AttentionUNet(nn.Module):

    """
    ResNet34 encoder with Attention-Guided U-Net decoder.

    IMPORTANT:
    This implementation uses weights=None.
    It does NOT load pretrained ImageNet weights.

    Input:
        B x 3 x H x W

    Output:
        B x 1 x H x W raw logits
    """

    def __init__(
        self,
        in_channels=3,
        out_channels=1,
        weights=None
    ):

        super().__init__()

        if in_channels != 3:

            raise ValueError(
                "ResNet34 ImageNet architecture expects 3 input channels."
            )

        if weights is not None:

            raise ValueError(
                "This architecture audit intentionally uses weights=None."
            )

        backbone = models.resnet34(weights=None)

        # ResNet34 encoder

        self.conv1 = backbone.conv1

        self.bn1 = backbone.bn1

        self.relu = backbone.relu

        self.maxpool = backbone.maxpool

        self.layer1 = backbone.layer1

        self.layer2 = backbone.layer2

        self.layer3 = backbone.layer3

        self.layer4 = backbone.layer4

        # Encoder channels:
        # Stem  : 64
        # Layer1: 64
        # Layer2: 128
        # Layer3: 256
        # Layer4: 512

        # Four Attention Gates

        self.ag4 = AttentionGate(256, 256)

        self.ag3 = AttentionGate(128, 128)

        self.ag2 = AttentionGate(64, 64)

        self.ag1 = AttentionGate(64, 64)

        # Decoder blocks

        self.dec4 = DecoderBlock(512, 256, 256)

        self.dec3 = DecoderBlock(256, 128, 128)

        self.dec2 = DecoderBlock(128, 64, 64)

        self.dec1 = DecoderBlock(64, 64, 64)

        # Final upsampling to input resolution

        self.final_up = nn.Sequential(

            nn.ConvTranspose2d(
                64,
                32,
                kernel_size=2,
                stride=2
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=False)
        )

        self.output_conv = nn.Conv2d(
            32,
            out_channels,
            kernel_size=1
        )

    def forward(self, x, return_attention=False):

        input_size = x.shape[2:]

        # ResNet34 encoder

        stem = self.relu(
            self.bn1(
                self.conv1(x)
            )
        )

        e1 = self.layer1(
            self.maxpool(stem)
        )

        e2 = self.layer2(e1)

        e3 = self.layer3(e2)

        e4 = self.layer4(e3)

        # Decoder stage 4

        up4 = F.interpolate(
            e4,
            size=e3.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        skip4, alpha4 = self.ag4(
            e3,
            up4,
            return_attention=True
        )

        d4 = self.dec4(
            e4,
            skip4
        )

        # Decoder stage 3

        up3 = F.interpolate(
            d4,
            size=e2.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        skip3, alpha3 = self.ag3(
            e2,
            up3,
            return_attention=True
        )

        d3 = self.dec3(
            d4,
            skip3
        )

        # Decoder stage 2

        up2 = F.interpolate(
            d3,
            size=e1.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        skip2, alpha2 = self.ag2(
            e1,
            up2,
            return_attention=True
        )

        d2 = self.dec2(
            d3,
            skip2
        )

        # Decoder stage 1

        up1 = F.interpolate(
            d2,
            size=stem.shape[2:],
            mode="bilinear",
            align_corners=False
        )

        skip1, alpha1 = self.ag1(
            stem,
            up1,
            return_attention=True
        )

        d1 = self.dec1(
            d2,
            skip1
        )

        # Final output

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
