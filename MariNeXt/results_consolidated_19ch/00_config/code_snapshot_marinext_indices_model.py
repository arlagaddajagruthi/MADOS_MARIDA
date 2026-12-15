"""
MariNeXt in plain PyTorch (no mmcv / mmseg dependency).

Layer-for-layer re-implementation of ../marinext/marinext_wrapper.py with the configuration
../marinext/configs/marinext.tiny.240x240.mados.py:
  backbone  MSCAN (embed dims 32/64/160/256, MLP ratios 8/8/4/4, depths 3/3/5/2, drop_path 0.1, BatchNorm)
  head      LightHamHead (channels 256, NMF rank 16, train/eval steps 6/7, GroupNorm(32), dropout 0.1)
Parameter names are identical to the original, so the published checkpoints
(trained_models/k/marinext_k.pth) load with strict=True (see selftest.py).
Weight initialisation follows MSCAN.init_weights and mmcv ConvModule / BaseDecodeHead defaults.

Why: the original code needs mmcv-full 1.3-1.6, which does not install on current Colab
(Python 3.11+/PyTorch 2.x). This module removes that dependency without changing the model.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ backbone
class DropPath(nn.Module):
    def __init__(self, p=0.):
        super().__init__(); self.p = p

    def forward(self, x):
        if self.p == 0. or not self.training:
            return x
        keep = 1 - self.p
        mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
        return x * mask / keep


class DWConv(nn.Module):
    def __init__(self, dim):
        super().__init__(); self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)

    def forward(self, x):
        return self.dwconv(x)


class Mlp(nn.Module):
    def __init__(self, dim, hidden, drop=0.):
        super().__init__()
        self.fc1 = nn.Conv2d(dim, hidden, 1); self.dwconv = DWConv(hidden); self.act = nn.GELU()
        self.fc2 = nn.Conv2d(hidden, dim, 1); self.drop = nn.Dropout(drop)

    def forward(self, x):
        x = self.drop(self.act(self.dwconv(self.fc1(x))))
        return self.drop(self.fc2(x))


class AttentionModule(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv0 = nn.Conv2d(dim, dim, 5, padding=2, groups=dim)
        self.conv0_1 = nn.Conv2d(dim, dim, (1, 7), padding=(0, 3), groups=dim)
        self.conv0_2 = nn.Conv2d(dim, dim, (7, 1), padding=(3, 0), groups=dim)
        self.conv1_1 = nn.Conv2d(dim, dim, (1, 11), padding=(0, 5), groups=dim)
        self.conv1_2 = nn.Conv2d(dim, dim, (11, 1), padding=(5, 0), groups=dim)
        self.conv2_1 = nn.Conv2d(dim, dim, (1, 21), padding=(0, 10), groups=dim)
        self.conv2_2 = nn.Conv2d(dim, dim, (21, 1), padding=(10, 0), groups=dim)
        self.conv3 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        u = x
        attn = self.conv0(x)
        a0 = self.conv0_2(self.conv0_1(attn))
        a1 = self.conv1_2(self.conv1_1(attn))
        a2 = self.conv2_2(self.conv2_1(attn))
        attn = self.conv3(attn + a0 + a1 + a2)
        return attn * u


class SpatialAttention(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.proj_1 = nn.Conv2d(dim, dim, 1); self.activation = nn.GELU()
        self.spatial_gating_unit = AttentionModule(dim); self.proj_2 = nn.Conv2d(dim, dim, 1)

    def forward(self, x):
        s = x
        x = self.proj_2(self.spatial_gating_unit(self.activation(self.proj_1(x))))
        return x + s


class Block(nn.Module):
    def __init__(self, dim, mlp_ratio, drop_path):
        super().__init__()
        self.norm1 = nn.BatchNorm2d(dim); self.attn = SpatialAttention(dim)
        self.drop_path = DropPath(drop_path) if drop_path > 0 else nn.Identity()
        self.norm2 = nn.BatchNorm2d(dim); self.mlp = Mlp(dim, int(dim * mlp_ratio))
        self.layer_scale_1 = nn.Parameter(1e-2 * torch.ones(dim))
        self.layer_scale_2 = nn.Parameter(1e-2 * torch.ones(dim))

    def forward(self, x):                                   # x: (B, C, H, W)
        x = x + self.drop_path(self.layer_scale_1[:, None, None] * self.attn(self.norm1(x)))
        x = x + self.drop_path(self.layer_scale_2[:, None, None] * self.mlp(self.norm2(x)))
        return x


class StemConv(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.proj = nn.Sequential(nn.Conv2d(cin, cout // 2, 3, 2, 1), nn.BatchNorm2d(cout // 2), nn.GELU(),
                                  nn.Conv2d(cout // 2, cout, 3, 2, 1), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.proj(x)


class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin, cout):
        super().__init__(); self.proj = nn.Conv2d(cin, cout, 3, 2, 1); self.norm = nn.BatchNorm2d(cout)

    def forward(self, x):
        return self.norm(self.proj(x))


class MSCAN(nn.Module):
    def __init__(self, in_chans=11, embed_dims=(32, 64, 160, 256), mlp_ratios=(8, 8, 4, 4),
                 depths=(3, 3, 5, 2), drop_path_rate=0.1):
        super().__init__()
        self.depths = depths
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            pe = StemConv(in_chans, embed_dims[0]) if i == 0 else OverlapPatchEmbed(embed_dims[i - 1], embed_dims[i])
            blk = nn.ModuleList([Block(embed_dims[i], mlp_ratios[i], dpr[cur + j]) for j in range(depths[i])])
            setattr(self, f'patch_embed{i + 1}', pe); setattr(self, f'block{i + 1}', blk)
            setattr(self, f'norm{i + 1}', nn.LayerNorm(embed_dims[i]))
            cur += depths[i]

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=.02); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight); nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
                nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x):
        outs = []
        for i in range(4):
            x = getattr(self, f'patch_embed{i + 1}')(x)
            for blk in getattr(self, f'block{i + 1}'):
                x = blk(x)
            x = getattr(self, f'norm{i + 1}')(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()
            outs.append(x)
        return outs


# ------------------------------------------------------------------ decode head
class ConvModule(nn.Module):
    """conv -> [GroupNorm] -> [ReLU], parameter names as mmcv ConvModule ('conv', 'gn')."""
    def __init__(self, cin, cout, norm=True, act=True, bias='auto'):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=(not norm) if bias == 'auto' else bias)
        self.gn = nn.GroupNorm(32, cout) if norm else None
        self.act = act

    def init_weights(self):
        nn.init.kaiming_normal_(self.conv.weight, a=0, mode='fan_out', nonlinearity='relu')
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
        if self.gn is not None:
            nn.init.ones_(self.gn.weight); nn.init.zeros_(self.gn.bias)

    def forward(self, x):
        x = self.conv(x)
        if self.gn is not None:
            x = self.gn(x)
        return F.relu(x, inplace=True) if self.act else x


class NMF2D(nn.Module):
    def __init__(self, R=16, train_steps=6, eval_steps=7):
        super().__init__()
        self.R, self.train_steps, self.eval_steps = R, train_steps, eval_steps
        self.fixed_bases = None            # set only by the self-test to reproduce a given random draw

    def _local_step(self, x, bases, coef):
        num = torch.bmm(x.transpose(1, 2), bases)
        den = coef.bmm(bases.transpose(1, 2).bmm(bases))
        coef = coef * num / (den + 1e-6)
        num = torch.bmm(x, coef)
        den = bases.bmm(coef.transpose(1, 2).bmm(coef))
        bases = bases * num / (den + 1e-6)
        return bases, coef

    def forward(self, x):
        B, C, H, W = x.shape
        x = x.view(B, C, H * W)
        if self.fixed_bases is not None:
            fb = self.fixed_bases.to(x)
            bases = (fb[None] if fb.dim() == 2 else fb).expand(B, -1, -1).contiguous()
        else:
            bases = F.normalize(torch.rand((B, C, self.R), device=x.device, dtype=x.dtype), dim=1)
        coef = F.softmax(torch.bmm(x.transpose(1, 2), bases), dim=-1)      # inv_t = 1
        for _ in range(self.train_steps if self.training else self.eval_steps):
            bases, coef = self._local_step(x, bases, coef)
        num = torch.bmm(x.transpose(1, 2), bases)
        den = coef.bmm(bases.transpose(1, 2).bmm(bases))
        coef = coef * num / (den + 1e-6)
        return torch.bmm(bases, coef.transpose(1, 2)).view(B, C, H, W)


class Hamburger(nn.Module):
    def __init__(self, ch=256, R=16):
        super().__init__()
        self.ham_in = ConvModule(ch, ch, norm=False, act=False, bias=True)
        self.ham = NMF2D(R)
        self.ham_out = ConvModule(ch, ch, norm=True, act=False)

    def forward(self, x):
        e = F.relu(self.ham_in(x), inplace=True)
        e = self.ham_out(self.ham(e))
        return F.relu(x + e, inplace=True)


class LightHamHead(nn.Module):
    def __init__(self, in_channels=(32, 64, 160, 256), channels=256, ham_channels=256, R=16,
                 num_classes=15, dropout=0.1):
        super().__init__()
        self.squeeze = ConvModule(sum(in_channels), ham_channels)
        self.hamburger = Hamburger(ham_channels, R)
        self.align = ConvModule(ham_channels, channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else None
        self.conv_seg = nn.Conv2d(channels, num_classes, 1)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, ConvModule):
                m.init_weights()
        nn.init.normal_(self.conv_seg.weight, 0, 0.01); nn.init.zeros_(self.conv_seg.bias)

    def forward(self, feats, return_intermediate=False):
        size = feats[0].shape[2:]
        x = torch.cat([F.interpolate(f, size=size, mode='bilinear', align_corners=False) for f in feats], 1)
        sq = self.squeeze(x)
        ham = self.hamburger(sq)
        al = self.align(ham)
        out = self.conv_seg(self.dropout(al) if self.dropout is not None else al)
        if return_intermediate:
            return out, dict(decoder_concat=x, decoder_squeeze=sq, decoder_hamburger=ham, decoder_align=al)
        return out


class MariNeXt(nn.Module):
    def __init__(self, in_chans=11, num_classes=15):
        super().__init__()
        self.backbone = MSCAN(in_chans=in_chans)
        self.decode_head = LightHamHead(num_classes=num_classes)
        self.backbone.init_weights(); self.decode_head.init_weights()

    def forward(self, x, return_intermediate=False):
        """Returns logits at 1/4 resolution (as the original); upsample with F.interpolate(bilinear)."""
        feats = self.backbone(x)
        if not return_intermediate:
            return self.decode_head(feats)
        out, inter = self.decode_head(feats, return_intermediate=True)
        inter = {**{f'backbone_stage{i + 1}': f for i, f in enumerate(feats)}, **inter, 'logits_quarter_res': out}
        return out, inter


def count_parameters(model):
    rows = []
    for name, mod in model.named_children():
        for sub, m in mod.named_children():
            rows.append((f'{name}.{sub}', sum(p.numel() for p in m.parameters())))
    return rows, sum(p.numel() for p in model.parameters())
