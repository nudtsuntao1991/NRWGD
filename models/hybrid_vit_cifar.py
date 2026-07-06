import math
import torch
import torch.nn as nn
import torch.nn.init as init

__all__ = [
    "HybridCIFARViT",
    "hybrid_vit_cifar_small",
    "hybrid_vit_cifar_fit",
]


class ConvStem(nn.Module):
    """
    CIFAR-friendly convolutional stem.

    Input:  [B, 3, 32, 32]
    Output: [B, embed_dim, 8, 8]

    We use GroupNorm instead of BatchNorm because BN can be unstable
    under non-IID random-walk training.
    """

    def __init__(self, in_chans=3, embed_dim=384):
        super(ConvStem, self).__init__()

        mid_dim = embed_dim // 2

        self.stem = nn.Sequential(
            nn.Conv2d(in_chans, mid_dim // 2, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=mid_dim // 2),
            nn.GELU(),

            nn.Conv2d(mid_dim // 2, mid_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=mid_dim),
            nn.GELU(),

            nn.Conv2d(mid_dim, embed_dim, kernel_size=3, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=embed_dim),
            nn.GELU(),

            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, stride=1, padding=1, bias=False),
            nn.GroupNorm(num_groups=8, num_channels=embed_dim),
            nn.GELU(),
        )

        self.num_patches = 8 * 8

    def forward(self, x):
        x = self.stem(x)          # [B, C, 8, 8]
        x = x.flatten(2)          # [B, C, 64]
        x = x.transpose(1, 2)     # [B, 64, C]
        return x


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, drop=0.0):
        super(Mlp, self).__init__()

        out_features = out_features or in_features
        hidden_features = hidden_features or in_features

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class Attention(nn.Module):
    def __init__(self, dim, num_heads=6, qkv_bias=True, attn_drop=0.0, proj_drop=0.0):
        super(Attention, self).__init__()

        assert dim % num_heads == 0

        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape

        qkv = self.qkv(x)
        qkv = qkv.reshape(B, N, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)

        q, k, v = qkv[0], qkv[1], qkv[2]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        x = x.transpose(1, 2).reshape(B, N, C)

        x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
    ):
        super(Block, self).__init__()

        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        hidden_dim = int(dim * mlp_ratio)
        self.mlp = Mlp(
            in_features=dim,
            hidden_features=hidden_dim,
            out_features=dim,
            drop=drop,
        )

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


class HybridCIFARViT(nn.Module):
    """
    Conv-stem ViT for CIFAR10/CIFAR100.

    This is much easier to optimize on CIFAR than a pure patch-embedding ViT.
    It uses:
        - Conv stem: 32x32 -> 8x8 tokens
        - Transformer encoder
        - Mean pooling
        - Linear classifier
    """

    def __init__(
        self,
        in_chans=3,
        num_classes=10,
        embed_dim=384,
        depth=10,
        num_heads=6,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
    ):
        super(HybridCIFARViT, self).__init__()

        self.embed_dim = embed_dim
        self.num_classes = num_classes

        self.patch_embed = ConvStem(
            in_chans=in_chans,
            embed_dim=embed_dim,
        )

        num_patches = self.patch_embed.num_patches

        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        self.blocks = nn.ModuleList([
            Block(
                dim=embed_dim,
                num_heads=num_heads,
                mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias,
                drop=drop_rate,
                attn_drop=attn_drop_rate,
            )
            for _ in range(depth)
        ])

        self.norm = nn.LayerNorm(embed_dim, eps=1e-6)
        self.head = nn.Linear(embed_dim, num_classes)

        self._initialize_weights()

    def _initialize_weights(self):
        init.trunc_normal_(self.pos_embed, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    init.zeros_(m.bias)

            elif isinstance(m, nn.Conv2d):
                fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                fan_out //= m.groups
                m.weight.data.normal_(0, math.sqrt(2.0 / fan_out))
                if m.bias is not None:
                    init.zeros_(m.bias)

            elif isinstance(m, nn.LayerNorm):
                init.zeros_(m.bias)
                init.ones_(m.weight)

            elif isinstance(m, nn.GroupNorm):
                init.zeros_(m.bias)
                init.ones_(m.weight)

    def forward_features(self, x):
        x = self.patch_embed(x)       # [B, 64, C]
        x = x + self.pos_embed
        x = self.pos_drop(x)

        for blk in self.blocks:
            x = blk(x)

        x = self.norm(x)
        x = x.mean(dim=1)             # mean pooling over 64 tokens
        return x

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


def hybrid_vit_cifar_small(in_dims=3, out_dims=10):
    """
    Smaller version. Try this first if GPU memory is limited.
    Around 9M parameters.
    """
    return HybridCIFARViT(
        in_chans=in_dims,
        num_classes=out_dims,
        embed_dim=320,
        depth=8,
        num_heads=5,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
    )


def hybrid_vit_cifar_fit(in_dims=3, out_dims=10):
    """
    Recommended version if your goal is to make CIFAR10 training accuracy
    reach 100% reliably.

    It is still much smaller than ViT-B, but has enough capacity and a
    CIFAR-friendly conv stem.
    """
    return HybridCIFARViT(
        in_chans=in_dims,
        num_classes=out_dims,
        embed_dim=384,
        depth=10,
        num_heads=6,
        mlp_ratio=4.0,
        drop_rate=0.0,
        attn_drop_rate=0.0,
    )


if __name__ == "__main__":
    model = hybrid_vit_cifar_fit(in_dims=3, out_dims=10)
    x = torch.randn(2, 3, 32, 32)
    y = model(x)

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    print("Output shape:", y.shape)
    print("Trainable parameters: {:.2f}M".format(num_params / 1e6))