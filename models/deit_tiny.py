import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = [
    "DeiTTiny",
    "deit_tiny",
    "deit_tiny_patch16_224",
]


def _to_2tuple(x):
    if isinstance(x, tuple):
        return x
    return (x, x)


def drop_path(x, drop_prob=0.0, training=False):
    """
    Drop paths, also called Stochastic Depth.
    """
    if drop_prob == 0.0 or not training:
        return x

    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (x.ndim - 1)

    random_tensor = keep_prob + torch.rand(
        shape,
        dtype=x.dtype,
        device=x.device,
    )
    random_tensor.floor_()

    return x.div(keep_prob) * random_tensor


class DropPath(nn.Module):
    def __init__(self, drop_prob=0.0):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)


class PatchEmbed(nn.Module):
    """
    Image to Patch Embedding.
    """

    def __init__(
        self,
        img_size=224,
        patch_size=16,
        in_dims=3,
        embed_dim=192,
    ):
        super(PatchEmbed, self).__init__()

        img_size = _to_2tuple(img_size)
        patch_size = _to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        self.grid_size = (
            img_size[0] // patch_size[0],
            img_size[1] // patch_size[1],
        )
        self.num_patches = self.grid_size[0] * self.grid_size[1]

        self.proj = nn.Conv2d(
            in_dims,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )

    def forward(self, x):
        x = self.proj(x)

        H, W = x.shape[-2], x.shape[-1]

        x = x.flatten(2).transpose(1, 2)

        return x, H, W


class Mlp(nn.Module):
    def __init__(
        self,
        in_features,
        hidden_features=None,
        out_features=None,
        drop=0.0,
    ):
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
    def __init__(
        self,
        dim,
        num_heads=3,
        qkv_bias=True,
        attn_drop=0.0,
        proj_drop=0.0,
    ):
        super(Attention, self).__init__()

        assert dim % num_heads == 0, "dim must be divisible by num_heads."

        self.num_heads = num_heads

        head_dim = dim // num_heads
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)

        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, N, C = x.shape

        qkv = self.qkv(x)

        qkv = qkv.reshape(
            B,
            N,
            3,
            self.num_heads,
            C // self.num_heads,
        )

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


class TransformerBlock(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop=0.0,
        attn_drop=0.0,
        drop_path_rate=0.0,
        norm_layer=None,
    ):
        super(TransformerBlock, self).__init__()

        norm_layer = norm_layer or nn.LayerNorm

        hidden_dim = int(dim * mlp_ratio)

        self.norm1 = norm_layer(dim)

        self.attn = Attention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
        )

        self.drop_path = (
            DropPath(drop_path_rate)
            if drop_path_rate > 0.0
            else nn.Identity()
        )

        self.norm2 = norm_layer(dim)

        self.mlp = Mlp(
            in_features=dim,
            hidden_features=hidden_dim,
            drop=drop,
        )

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))

        x = x + self.drop_path(self.mlp(self.norm2(x)))

        return x


class DeiTTiny(nn.Module):
    """
    DeiT-Tiny model.

    Default setting follows DeiT-Tiny Patch16 @ 224x224:

        patch_size = 16
        embed_dim = 192
        depth = 12
        num_heads = 3
        mlp_ratio = 4

    Args:
        in_dims: input image channels, usually 3.
        out_channels: number of classes.
        img_size: input image size used to initialize positional embedding.
        patch_size: patch size.
    """

    def __init__(
        self,
        in_dims=3,
        out_channels=10,
        img_size=224,
        patch_size=16,
        embed_dim=192,
        depth=12,
        num_heads=3,
        mlp_ratio=4.0,
        qkv_bias=True,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        drop_path_rate=0.0,
    ):
        super(DeiTTiny, self).__init__()

        norm_layer = lambda dim: nn.LayerNorm(dim, eps=1e-6)

        self.patch_embed = PatchEmbed(
            img_size=img_size,
            patch_size=patch_size,
            in_dims=in_dims,
            embed_dim=embed_dim,
        )

        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.pos_embed = nn.Parameter(
            torch.zeros(1, num_patches + 1, embed_dim)
        )

        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = torch.linspace(0, drop_path_rate, depth).tolist()

        self.blocks = nn.Sequential(
            *[
                TransformerBlock(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    drop=drop_rate,
                    attn_drop=attn_drop_rate,
                    drop_path_rate=dpr[i],
                    norm_layer=norm_layer,
                )
                for i in range(depth)
            ]
        )

        self.norm = norm_layer(embed_dim)

        self.classifier = nn.Linear(embed_dim, out_channels)

        self._initialize_weights()

    def _get_pos_embed(self, H, W):
        """
        Get positional embedding.

        If input size differs from initialized img_size,
        interpolate patch position embedding.
        """
        old_H, old_W = self.patch_embed.grid_size

        if H == old_H and W == old_W:
            return self.pos_embed

        cls_pos_embed = self.pos_embed[:, :1, :]
        patch_pos_embed = self.pos_embed[:, 1:, :]

        dim = patch_pos_embed.shape[-1]

        patch_pos_embed = patch_pos_embed.reshape(
            1,
            old_H,
            old_W,
            dim,
        )

        patch_pos_embed = patch_pos_embed.permute(0, 3, 1, 2)

        patch_pos_embed = F.interpolate(
            patch_pos_embed,
            size=(H, W),
            mode="bicubic",
            align_corners=False,
        )

        patch_pos_embed = patch_pos_embed.permute(0, 2, 3, 1)
        patch_pos_embed = patch_pos_embed.reshape(1, H * W, dim)

        pos_embed = torch.cat(
            (cls_pos_embed, patch_pos_embed),
            dim=1,
        )

        return pos_embed

    def forward(self, x):
        B = x.shape[0]

        x, H, W = self.patch_embed(x)

        cls_tokens = self.cls_token.expand(B, -1, -1)

        x = torch.cat((cls_tokens, x), dim=1)

        x = x + self._get_pos_embed(H, W)
        x = self.pos_drop(x)

        x = self.blocks(x)
        x = self.norm(x)

        cls_token_final = x[:, 0]

        x = self.classifier(cls_token_final)

        return x

    def _initialize_weights(self):
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.trunc_normal_(m.weight, std=0.02)

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight,
                    mode="fan_out",
                    nonlinearity="relu",
                )

                if m.bias is not None:
                    nn.init.zeros_(m.bias)

            elif isinstance(m, nn.LayerNorm):
                nn.init.zeros_(m.bias)
                nn.init.ones_(m.weight)


def deit_tiny(in_dims=3, out_dims=10, img_size=224, patch_size=16):
    """
    DeiT-Tiny model.
    """
    return DeiTTiny(
        in_dims=in_dims,
        out_channels=out_dims,
        img_size=img_size,
        patch_size=patch_size,
    )


def deit_tiny_patch16_224(in_dims=3, out_dims=10):
    """
    Standard DeiT-Tiny Patch16 @ 224x224.
    """
    return DeiTTiny(
        in_dims=in_dims,
        out_channels=out_dims,
        img_size=224,
        patch_size=16,
    )