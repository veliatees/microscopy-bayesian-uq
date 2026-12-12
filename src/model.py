import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two 3x3 convolutions with BatchNorm, ReLU, and optional spatial Dropout2d."""

    def __init__(self, in_ch: int, out_ch: int, dropout_p: float = 0.0):
        super().__init__()
        layers = [
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        ]
        if dropout_p > 0.0:
            layers.append(nn.Dropout2d(p=dropout_p))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BayesianUNet(nn.Module):
    """Compact 4-level U-Net with spatial Dropout2d in deeper blocks for MC Dropout."""

    def __init__(self, in_ch: int = 3, num_classes: int = 3, base: int = 32, dropout_p: float = 0.2):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # Encoder (left arm of the U: shrink H,W by 2 at each step, deepen channels)
        self.enc1 = ConvBlock(in_ch, base, dropout_p=0.0)
        self.enc2 = ConvBlock(base, base * 2, dropout_p=0.0)
        self.enc3 = ConvBlock(base * 2, base * 4, dropout_p=dropout_p)
        self.enc4 = ConvBlock(base * 4, base * 8, dropout_p=dropout_p)

        # Bottleneck (bottom of the U: H/16 x W/16)
        self.bottleneck = ConvBlock(base * 8, base * 16, dropout_p=dropout_p)

        # Decoder (right arm of the U: upsample x2 and fuse with matching encoder skip)
        self.up4 = nn.ConvTranspose2d(base * 16, base * 8, kernel_size=2, stride=2)
        self.dec4 = ConvBlock(base * 16, base * 8, dropout_p=dropout_p)

        self.up3 = nn.ConvTranspose2d(base * 8, base * 4, kernel_size=2, stride=2)
        self.dec3 = ConvBlock(base * 8, base * 4, dropout_p=dropout_p)

        self.up2 = nn.ConvTranspose2d(base * 4, base * 2, kernel_size=2, stride=2)
        self.dec2 = ConvBlock(base * 4, base * 2, dropout_p=0.0)

        self.up1 = nn.ConvTranspose2d(base * 2, base, kernel_size=2, stride=2)
        self.dec1 = ConvBlock(base * 2, base, dropout_p=0.0)

        # Final 1x1 conv maps 32 features per pixel -> 3 raw class logits
        self.head = nn.Conv2d(base, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)                        # H,     W
        e2 = self.enc2(self.pool(e1))            # H/2,   W/2
        e3 = self.enc3(self.pool(e2))            # H/4,   W/4
        e4 = self.enc4(self.pool(e3))            # H/8,   W/8
        b = self.bottleneck(self.pool(e4))       # H/16,  W/16

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))
        return self.head(d1)                     # (B, 3, H, W) raw logits

    def enable_mc_dropout(self) -> None:
        """Keep BatchNorm frozen in eval mode while turning ONLY Dropout2d on."""
        self.eval()
        for module in self.modules():
            if isinstance(module, nn.Dropout2d):
                module.train()