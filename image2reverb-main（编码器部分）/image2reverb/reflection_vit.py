# ========================== image2reverb/geometry_vit.py ==========================
import torch
import torch.nn as nn

class ReflectionViT(nn.Module):
    """
    Reflection Module: Vision Transformer for reflection maps
    对应论文中的 F_vt
    """
    def __init__(
        self,
        in_channels=3,
        embed_dim=128,
        patch_size=16,
        num_layers=4,
        num_heads=4,
        mlp_dim=256
    ):
        super().__init__()

        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )

    def forward(self, x):
        # x = x[ 0, ...]
        # x = x.cuda()
        # print('AAA',x.shape) #[B,3,224,224]
        """
        x: [B, 3, H, W]
        return: [B, 128]
        """
        x = self.patch_embed(x)                 # [B, 128, H', W']
        x = x.flatten(2).transpose(1, 2)        # [B, Np, 128]
        x = self.transformer(x)                 # [B, Np, 128]
        x = x.mean(dim=1)                       # [B, 128]
        return x


class ReflectionEncoder365(nn.Module):
    """
    ViT + MLP → 365 维反射条件特征
    对应论文中反射条件向量 g_rf
    """
    def __init__(self, vit: ReflectionViT, embed_dim=128, out_dim=100):
        super().__init__()
        self.vit = vit
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Linear(embed_dim, out_dim)
        )

    def forward(self, x):
        """
        x: [B, 3, H, W]
        return: [B, 365]
        """
        x = self.vit(x)     # [B, 128]
        x = self.mlp(x)     # [B, 100]
        return x
