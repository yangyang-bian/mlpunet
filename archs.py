import torch
import torch.nn.functional as F
from utils import *
from timm.layers import DropPath, trunc_normal_, to_2tuple
import math
import torch.nn as nn

__all__ = ['MLPUNet']


def conv1x1(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=1, bias=False)
class MixerBlock(nn.Module):
    """
    Token-Mixer + Channel-Mixer 版本（MLP-Mixer 风格）
    参数
    ----
    dim : 通道数 C
    seq_len : token 数 N = H×W
    token_ratio : token MLP 隐层缩放系数
    channel_ratio : channel MLP 隐层缩放系数
    drop_path : Stochastic Depth 比例
    """
    def __init__(self,
                 dim: int,
                 seq_len: int,
                 token_ratio: float = 0.25,
                 channel_ratio: int = 4,
                 drop_path: float = 0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)

        # 一次性注册 token-mixing MLP
        token_dim      = int(seq_len * token_ratio)
        self.token_mlp = MlpBlock(seq_len, token_dim)

        # channel-mixing MLP
        self.channel_mlp = MlpBlock(dim, int(dim * channel_ratio))

        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: [B, N, C]
        # Token mixing
        y = self.token_mlp(self.ln1(x).transpose(1, 2)).transpose(1, 2)
        x = x + self.drop_path(y)

        # Channel mixing
        z = self.channel_mlp(self.ln2(x))
        x = x + self.drop_path(z)
        return x


#mlp_mixe函数
#线性层
class MlpBlock(nn.Module):
    def __init__(self, in_mlp_dim, out_mlp_dim):
        super(MlpBlock, self).__init__()
        self.dense1 = nn.Linear(in_mlp_dim, out_mlp_dim)
        self.gelu = nn.GELU()
        self.dense2 = nn.Linear(out_mlp_dim, in_mlp_dim)
        self.drop = nn.Dropout(0.1)

    def forward(self, x):
        y = self.dense1(x)
        y = self.gelu(y)
        y = self.drop(y)
        y = self.dense2(y)
        y = self.drop(y)
        return y



class DWConv(nn.Module):
    def __init__(self, dim=768):
        super(DWConv, self).__init__()
        self.dwconv = nn.Conv2d(dim, dim, 3, 1, 1, bias=True, groups=dim)
        self.point_conv = nn.Conv2d(dim, dim, 1, 1, 0, bias=True, groups=1)

    def forward(self, x, H, W):
        x = self.dwconv(x)
        x = self.point_conv(x)
        return x


class Feature_Incentive_Block(nn.Module):
    def __init__(self, img_size=224, patch_size=7, stride=4, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=stride,
                              padding=(patch_size[0] // 2, patch_size[1] // 2))
        self.norm = nn.LayerNorm(embed_dim)
        self.act = nn.GELU()
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            trunc_normal_(m.weight, std=.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
            fan_out //= m.groups
            m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                m.bias.data.zero_()

    def forward(self, x):
        x = self.proj(x)
        _, _, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = self.act(x)
        x = self.norm(x)
        return x, H, W


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class D_DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(D_DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, padding=1),
            nn.BatchNorm2d(in_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class MLPUNet(nn.Module):
    
    
    def __init__(self, num_classes: int,
                 input_channels: int = 3,
                 deep_supervision: bool = False,
                 img_size: int = 224,
                 embed_dims: list = [16, 32, 64, 128, 256],
                 **kwargs):
        super().__init__()

        # ---------- 序列长度（Bug ② 修复） ----------
        self.seq_len1 = (img_size // 8)  ** 2    
        self.seq_len2 = (img_size // 16) ** 2   
        self.seq_len3 = (img_size // 8)  ** 2   

        # ---------- 编码器 ----------
        self.conv1 = DoubleConv(input_channels, embed_dims[0])
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(embed_dims[0], embed_dims[1])
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(embed_dims[1], embed_dims[2])
        self.pool3 = nn.MaxPool2d(2)
        self.pool4 = nn.MaxPool2d(2)

        # ---------- FI Blocks ----------
        self.FIBlock1 = Feature_Incentive_Block(img_size // 4, 3, 1,
                                                embed_dims[2], embed_dims[3])
        self.FIBlock2 = Feature_Incentive_Block(img_size // 8, 3, 1,
                                                embed_dims[3], embed_dims[4])
        self.FIBlock3 = Feature_Incentive_Block(img_size // 8, 3, 1,
                                                embed_dims[4], embed_dims[3])

        # ---------- Mixer Blocks（Bug ① 修复后使用新接口） ----------
        depth_mlp = 5     
        self.block1 = nn.ModuleList([
            MixerBlock(embed_dims[3], self.seq_len1) for _ in range(depth_mlp)
        ])
        self.block2 = nn.ModuleList([
            MixerBlock(embed_dims[4], self.seq_len2) for _ in range(depth_mlp)
        ])
        self.block3 = nn.ModuleList([
            MixerBlock(embed_dims[3], self.seq_len3) for _ in range(depth_mlp)
        ])

        # ---------- 归一化（可根据需要改成 LayerNorm） ----------
        self.norm1 = nn.Identity()
        self.norm2 = nn.Identity()
        self.norm3 = nn.Identity()

        # ---------- 解码器 ----------
        self.FIBlock4 = nn.Conv2d(embed_dims[3], embed_dims[2], 3, 1, 1)
        self.dbn4     = nn.BatchNorm2d(embed_dims[2])

        self.decoder3 = D_DoubleConv(embed_dims[2], embed_dims[1])
        self.decoder2 = D_DoubleConv(embed_dims[1], embed_dims[0])
        self.decoder1 = D_DoubleConv(embed_dims[0], 8)

        self.final = nn.Conv2d(8, num_classes, 1)

    # ------------------------------ forward ------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.size(0)

        # Stage 1-3 (Conv encoder)
        t1 = self.conv1(x)
        t2 = self.conv2(self.pool1(t1))
        t3 = self.conv3(self.pool2(t2))
        out = self.pool3(t3)

        # Stage 4
        out, H, W = self.FIBlock1(out)
        for blk in self.block1:
            out = blk(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2)   # (B,C,H,W)
        t4 = out                                             # skip
        out = self.pool4(out)

        # Bottleneck
        out, H, W = self.FIBlock2(out)
        for blk in self.block2:
            out = blk(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        out, H, W = self.FIBlock3(out)
        out = out.reshape(B, H, W, -1).permute(0, 3, 1, 2)
        out = F.interpolate(out, scale_factor=2, mode='bilinear')

        # Stage 4 (Decoder side)
        out = out + t4
        out = out.flatten(2).transpose(1, 2)
        for blk in self.block3:
            out = blk(out)
        out = out.reshape(B, H * 2, W * 2, -1).permute(0, 3, 1, 2)
        out = F.interpolate(F.relu(self.dbn4(self.FIBlock4(out))),
                            scale_factor=2, mode='bilinear')

        # Decoder 3-1
        out = out + t3
        out = F.interpolate(self.decoder3(out), scale_factor=2, mode='bilinear')
        out = out + t2
        out = F.interpolate(self.decoder2(out), scale_factor=2, mode='bilinear')
        out = out + t1
        out = self.decoder1(out)

        return self.final(out)

