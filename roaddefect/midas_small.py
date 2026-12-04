from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F

class _ResidualConvUnit(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.act = nn.ReLU(False)

    def forward(self, x):
        out = self.conv1(self.act(x))
        out = self.conv2(self.act(out))
        return out + x

class _FusionBlock(nn.Module):
    def __init__(self, features, expand=False):
        super().__init__()
        out = features // 2 if expand else features
        self.out_conv = nn.Conv2d(features, out, 1, 1, 0, bias=True)
        self.resConfUnit1 = _ResidualConvUnit(features)
        self.resConfUnit2 = _ResidualConvUnit(features)

    def forward(self, *xs):
        output = xs[0]
        if len(xs) == 2:
            output = output + self.resConfUnit1(xs[1])
        output = self.resConfUnit2(output)
        output = F.interpolate(output, scale_factor=2, mode="bilinear", align_corners=True)
        return self.out_conv(output)

class _Interpolate(nn.Module):
    def forward(self, x):
        return F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)

class MidasSmall(nn.Module):
    def __init__(self, features=64):
        super().__init__()
        eff = timm.create_model("tf_efficientnet_lite3", pretrained=False, exportable=True)
        self.pretrained = nn.Module()
        self.pretrained.layer1 = nn.Sequential(eff.conv_stem, eff.bn1, nn.Identity(), *eff.blocks[0:2])
        self.pretrained.layer2 = nn.Sequential(*eff.blocks[2:3])
        self.pretrained.layer3 = nn.Sequential(*eff.blocks[3:5])
        self.pretrained.layer4 = nn.Sequential(*eff.blocks[5:9])
        ins = [32, 48, 136, 384]
        outs = [features, features * 2, features * 4, features * 8]
        s = nn.Module()
        s.layer1_rn = nn.Conv2d(ins[0], outs[0], 3, 1, 1, bias=False)
        s.layer2_rn = nn.Conv2d(ins[1], outs[1], 3, 1, 1, bias=False)
        s.layer3_rn = nn.Conv2d(ins[2], outs[2], 3, 1, 1, bias=False)
        s.layer4_rn = nn.Conv2d(ins[3], outs[3], 3, 1, 1, bias=False)
        s.refinenet4 = _FusionBlock(outs[3], expand=True)
        s.refinenet3 = _FusionBlock(outs[2], expand=True)
        s.refinenet2 = _FusionBlock(outs[1], expand=True)
        s.refinenet1 = _FusionBlock(outs[0], expand=False)
        s.output_conv = nn.Sequential(
            nn.Conv2d(features, features // 2, 3, 1, 1), _Interpolate(),
            nn.Conv2d(features // 2, 32, 3, 1, 1), nn.ReLU(False),
            nn.Conv2d(32, 1, 1, 1, 0), nn.ReLU(True), nn.Identity(),
        )
        self.scratch = s

    def forward(self, x):
        l1 = self.pretrained.layer1(x)
        l2 = self.pretrained.layer2(l1)
        l3 = self.pretrained.layer3(l2)
        l4 = self.pretrained.layer4(l3)
        s = self.scratch
        p4 = s.refinenet4(s.layer4_rn(l4))
        p3 = s.refinenet3(p4, s.layer3_rn(l3))
        p2 = s.refinenet2(p3, s.layer2_rn(l2))
        p1 = s.refinenet1(p2, s.layer1_rn(l1))
        return s.output_conv(p1).squeeze(1)

def load_midas_small(path: str, device: str = "cpu") -> MidasSmall:
    model = MidasSmall()
    sd = torch.load(path, map_location="cpu", weights_only=True)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
    if real_missing or unexpected:
        raise RuntimeError(f"MiDaS weights mismatch: missing={real_missing[:5]} unexpected={unexpected[:5]}")
    return model.eval().to(device)
