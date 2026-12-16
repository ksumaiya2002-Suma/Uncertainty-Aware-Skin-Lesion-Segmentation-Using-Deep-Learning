
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """
    Additive Attention Gate for Attention U-Net.

    Inputs:
        x: Encoder skip feature
        g: Upsampled decoder gating feature

    Output:
        Attention-refined encoder feature
        Optional attention coefficient map
    """

    def __init__(
        self,
        skip_channels,
        gating_channels,
        inter_channels=None
    ):
        super().__init__()

        if inter_channels is None:
            inter_channels = max(1, skip_channels // 2)

        self.skip_channels = skip_channels
        self.gating_channels = gating_channels
        self.inter_channels = inter_channels

        self.theta_x = nn.Sequential(
            nn.Conv2d(
                skip_channels,
                inter_channels,
                kernel_size=1,
                bias=False
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.phi_g = nn.Sequential(
            nn.Conv2d(
                gating_channels,
                inter_channels,
                kernel_size=1,
                bias=True
            ),
            nn.BatchNorm2d(inter_channels)
        )

        self.psi = nn.Sequential(
            nn.Conv2d(
                inter_channels,
                1,
                kernel_size=1,
                bias=True
            ),
            nn.BatchNorm2d(1),
            nn.Sigmoid()
        )

        self.relu = nn.ReLU(inplace=False)

    def forward(self, x, g, return_attention=False):

        if x.ndim != 4 or g.ndim != 4:
            raise ValueError(
                "Both inputs must be 4D NCHW tensors."
            )

        if x.shape[0] != g.shape[0]:
            raise ValueError(
                "Batch dimensions must match."
            )

        if x.shape[1] != self.skip_channels:
            raise ValueError(
                f"Expected skip channels {self.skip_channels}, "
                f"received {x.shape[1]}"
            )

        if g.shape[1] != self.gating_channels:
            raise ValueError(
                f"Expected gating channels {self.gating_channels}, "
                f"received {g.shape[1]}"
            )

        # Align spatial dimensions when necessary.
        if g.shape[2:] != x.shape[2:]:
            g = F.interpolate(
                g,
                size=x.shape[2:],
                mode="bilinear",
                align_corners=False
            )

        x_projected = self.theta_x(x)
        g_projected = self.phi_g(g)

        combined = self.relu(
            x_projected + g_projected
        )

        attention = self.psi(combined)

        # Element-wise attention refinement.
        output = x * attention

        if return_attention:
            return output, attention

        return output
