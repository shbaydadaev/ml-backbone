"""Clean, self-contained PyTorch implementation of CvT.

Architecture: "CvT: Introducing Convolutions to Vision Transformers"
Official reference: https://github.com/microsoft/CvT

The implementation follows the official CvT classification model design:
  * three hierarchical transformer stages
  * convolutional token embedding at each stage
  * depthwise-convolution + BN projections for Q/K/V
  * K/V spatial reduction with stride=2 in the standard models
  * CLS token only in the last stage
  * no positional embeddings

It intentionally preserves the official attention scaling rule (embed_dim**-0.5)
for architectural fidelity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Literal, Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F


ProjectionMethod = Literal["dw_bn", "avg", "linear"]


class QuickGELU(nn.Module):
    """Activation used by the official CvT classification factory."""

    def forward(self, x: Tensor) -> Tensor:
        return x * torch.sigmoid(1.702 * x)


class DropPath(nn.Module):
    """Stochastic depth applied per sample."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: Tensor) -> Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(
            shape, dtype=x.dtype, device=x.device
        )
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class MLP(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int,
        drop: float = 0.0,
        act_layer: type[nn.Module] = QuickGELU,
    ) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim)
        self.act = act_layer()
        self.drop1 = nn.Dropout(drop)
        self.fc2 = nn.Linear(hidden_dim, dim)
        self.drop2 = nn.Dropout(drop)

    def forward(self, x: Tensor) -> Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class ConvTokenEmbedding(nn.Module):
    """Convolutional token embedding used at the start of every CvT stage.

    Input : [B, C_in, H, W]
    Output: [B, C_out, H', W']
    """

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        kernel_size: int,
        stride: int,
        padding: int,
        norm_layer: type[nn.Module] = nn.LayerNorm,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
        )
        self.norm = norm_layer(embed_dim)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        b, c, h, w = x.shape
        x = x.flatten(2).transpose(1, 2)  # [B, HW, C]
        x = self.norm(x)
        x = x.transpose(1, 2).reshape(b, c, h, w)
        return x


class SpatialProjection(nn.Module):
    """Spatial projection used before the linear Q/K/V projections.

    In the official CvT `dw_bn` mode this is:
        depthwise Conv2d -> BatchNorm2d -> flatten spatial tokens

    No pointwise convolution is used here; the following nn.Linear performs
    the channel projection.
    """

    def __init__(
        self,
        dim: int,
        method: ProjectionMethod,
        kernel_size: int,
        stride: int,
        padding: int,
    ) -> None:
        super().__init__()
        self.method = method

        if method == "dw_bn":
            self.op: Optional[nn.Module] = nn.Sequential(
                nn.Conv2d(
                    dim,
                    dim,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=padding,
                    groups=dim,
                    bias=False,
                ),
                nn.BatchNorm2d(dim),
            )
        elif method == "avg":
            self.op = nn.AvgPool2d(
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                ceil_mode=True,
            )
        elif method == "linear":
            self.op = None
        else:
            raise ValueError(f"Unknown projection method: {method}")

    def forward(self, x: Tensor) -> Tensor:
        if self.op is not None:
            x = self.op(x)
        return x.flatten(2).transpose(1, 2)  # [B, N, C]


class ConvolutionalAttention(nn.Module):
    """Multi-head self-attention with convolutional Q/K/V projection."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
        method: ProjectionMethod = "dw_bn",
        kernel_size: int = 3,
        stride_q: int = 1,
        stride_kv: int = 2,
        padding_q: int = 1,
        padding_kv: int = 1,
        with_cls_token: bool = False,
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.with_cls_token = with_cls_token

        # This matches the official Microsoft implementation.
        self.scale = dim ** -0.5

        q_method: ProjectionMethod = "linear" if method == "avg" else method
        self.conv_proj_q = SpatialProjection(
            dim, q_method, kernel_size, stride_q, padding_q
        )
        self.conv_proj_k = SpatialProjection(
            dim, method, kernel_size, stride_kv, padding_kv
        )
        self.conv_proj_v = SpatialProjection(
            dim, method, kernel_size, stride_kv, padding_kv
        )

        self.proj_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_k = nn.Linear(dim, dim, bias=qkv_bias)
        self.proj_v = nn.Linear(dim, dim, bias=qkv_bias)

        self.attn_drop = nn.Dropout(attn_drop)
        self.out_proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def _conv_qkv(self, x: Tensor, h: int, w: int) -> Tuple[Tensor, Tensor, Tensor]:
        if self.with_cls_token:
            cls_token, spatial = x[:, :1], x[:, 1:]
        else:
            cls_token = None
            spatial = x

        b, n, c = spatial.shape
        if n != h * w:
            raise ValueError(f"Expected {h*w} spatial tokens, got {n}")

        spatial = spatial.transpose(1, 2).reshape(b, c, h, w)

        q = self.conv_proj_q(spatial)
        k = self.conv_proj_k(spatial)
        v = self.conv_proj_v(spatial)

        if cls_token is not None:
            # The CLS token bypasses the spatial convolution, exactly as in
            # the reference implementation, then receives the linear Q/K/V
            # projection together with the spatial tokens.
            q = torch.cat((cls_token, q), dim=1)
            k = torch.cat((cls_token, k), dim=1)
            v = torch.cat((cls_token, v), dim=1)

        return q, k, v

    def _split_heads(self, x: Tensor) -> Tensor:
        b, n, _ = x.shape
        return x.reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        q, k, v = self._conv_qkv(x, h, w)

        q = self._split_heads(self.proj_q(q))  # [B, heads, Nq, d]
        k = self._split_heads(self.proj_k(k))  # [B, heads, Nk, d]
        v = self._split_heads(self.proj_v(v))  # [B, heads, Nk, d]

        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)
        attn = self.attn_drop(attn)

        x = attn @ v
        x = x.transpose(1, 2).reshape(x.shape[0], x.shape[2], self.dim)
        x = self.out_proj(x)
        x = self.proj_drop(x)
        return x


class CvTBlock(nn.Module):
    """Pre-norm CvT transformer block."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = True,
        drop: float = 0.0,
        attn_drop: float = 0.0,
        drop_path: float = 0.0,
        method: ProjectionMethod = "dw_bn",
        kernel_size: int = 3,
        stride_q: int = 1,
        stride_kv: int = 2,
        padding_q: int = 1,
        padding_kv: int = 1,
        with_cls_token: bool = False,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        act_layer: type[nn.Module] = QuickGELU,
    ) -> None:
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = ConvolutionalAttention(
            dim=dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            attn_drop=attn_drop,
            proj_drop=drop,
            method=method,
            kernel_size=kernel_size,
            stride_q=stride_q,
            stride_kv=stride_kv,
            padding_q=padding_q,
            padding_kv=padding_kv,
            with_cls_token=with_cls_token,
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(
            dim=dim,
            hidden_dim=int(dim * mlp_ratio),
            drop=drop,
            act_layer=act_layer,
        )

    def forward(self, x: Tensor, h: int, w: int) -> Tensor:
        x = x + self.drop_path(self.attn(self.norm1(x), h, w))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


@dataclass(frozen=True)
class StageSpec:
    patch_size: int
    patch_stride: int
    patch_padding: int
    embed_dim: int
    depth: int
    num_heads: int
    mlp_ratio: float = 4.0
    qkv_bias: bool = True
    drop_rate: float = 0.0
    attn_drop_rate: float = 0.0
    drop_path_rate: float = 0.0
    with_cls_token: bool = False
    qkv_proj_method: ProjectionMethod = "dw_bn"
    kernel_qkv: int = 3
    padding_q: int = 1
    padding_kv: int = 1
    stride_q: int = 1
    stride_kv: int = 2


class CvTStage(nn.Module):
    """One hierarchical CvT stage: ConvEmbed -> N x CvTBlock."""

    def __init__(
        self,
        in_channels: int,
        spec: StageSpec,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        act_layer: type[nn.Module] = QuickGELU,
    ) -> None:
        super().__init__()
        self.embed_dim = spec.embed_dim
        self.with_cls_token = spec.with_cls_token

        self.patch_embed = ConvTokenEmbedding(
            in_channels=in_channels,
            embed_dim=spec.embed_dim,
            kernel_size=spec.patch_size,
            stride=spec.patch_stride,
            padding=spec.patch_padding,
            norm_layer=norm_layer,
        )

        if self.with_cls_token:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, spec.embed_dim))
        else:
            self.register_parameter("cls_token", None)

        self.pos_drop = nn.Dropout(spec.drop_rate)

        dpr = torch.linspace(0.0, spec.drop_path_rate, spec.depth).tolist()
        self.blocks = nn.ModuleList(
            [
                CvTBlock(
                    dim=spec.embed_dim,
                    num_heads=spec.num_heads,
                    mlp_ratio=spec.mlp_ratio,
                    qkv_bias=spec.qkv_bias,
                    drop=spec.drop_rate,
                    attn_drop=spec.attn_drop_rate,
                    drop_path=dpr[i],
                    method=spec.qkv_proj_method,
                    kernel_size=spec.kernel_qkv,
                    stride_q=spec.stride_q,
                    stride_kv=spec.stride_kv,
                    padding_q=spec.padding_q,
                    padding_kv=spec.padding_kv,
                    with_cls_token=spec.with_cls_token,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                )
                for i in range(spec.depth)
            ]
        )

        if self.cls_token is not None:
            nn.init.trunc_normal_(self.cls_token, std=0.02)

    def forward(self, x: Tensor) -> Tuple[Tensor, Optional[Tensor]]:
        x = self.patch_embed(x)
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # [B, HW, C]

        if self.cls_token is not None:
            cls = self.cls_token.expand(b, -1, -1)
            tokens = torch.cat((cls, tokens), dim=1)

        # CvT deliberately has no positional embedding.
        tokens = self.pos_drop(tokens)

        for block in self.blocks:
            tokens = block(tokens, h, w)

        cls_token: Optional[Tensor]
        if self.cls_token is not None:
            cls_token = tokens[:, :1]
            tokens = tokens[:, 1:]
        else:
            cls_token = None

        x = tokens.transpose(1, 2).reshape(b, c, h, w)
        return x, cls_token


class CvT(nn.Module):
    """Hierarchical Convolutional vision Transformer for classification."""

    def __init__(
        self,
        stages: Sequence[StageSpec],
        in_channels: int = 3,
        num_classes: int = 1000,
        norm_layer: type[nn.Module] = nn.LayerNorm,
        act_layer: type[nn.Module] = QuickGELU,
    ) -> None:
        super().__init__()
        if not stages:
            raise ValueError("CvT requires at least one stage")

        modules: List[CvTStage] = []
        current_channels = in_channels
        for spec in stages:
            modules.append(
                CvTStage(
                    in_channels=current_channels,
                    spec=spec,
                    norm_layer=norm_layer,
                    act_layer=act_layer,
                )
            )
            current_channels = spec.embed_dim

        self.stages = nn.ModuleList(modules)
        self.final_dim = stages[-1].embed_dim
        self.final_uses_cls_token = stages[-1].with_cls_token
        self.norm = norm_layer(self.final_dim)
        self.head = (
            nn.Linear(self.final_dim, num_classes)
            if num_classes > 0
            else nn.Identity()
        )

        self.apply(self._init_weights)
        # self.apply reinitializes the CLS token only if it is Linear/Norm,
        # so the explicit trunc-normal initialization in CvTStage is preserved.
        if isinstance(self.head, nn.Linear):
            nn.init.trunc_normal_(self.head.weight, std=0.02)
            if self.head.bias is not None:
                nn.init.zeros_(self.head.bias)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.trunc_normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward_features(
        self, x: Tensor, return_intermediates: bool = False
    ) -> Tensor | Tuple[Tensor, List[Tensor]]:
        intermediates: List[Tensor] = []
        cls_token: Optional[Tensor] = None

        for stage in self.stages:
            x, cls_token = stage(x)
            if return_intermediates:
                intermediates.append(x)

        if self.final_uses_cls_token:
            if cls_token is None:
                raise RuntimeError("Final stage is configured for CLS token but returned none")
            features = self.norm(cls_token).squeeze(1)  # keeps batch dim for B=1
        else:
            tokens = x.flatten(2).transpose(1, 2)
            features = self.norm(tokens).mean(dim=1)

        if return_intermediates:
            return features, intermediates
        return features

    def forward(self, x: Tensor) -> Tensor:
        return self.head(self.forward_features(x))


# ---------------------------------------------------------------------------
# Official model configurations
# ---------------------------------------------------------------------------


def _standard_stages(
    dims: Sequence[int],
    heads: Sequence[int],
    depths: Sequence[int],
    drop_path_rates: Sequence[float],
) -> List[StageSpec]:
    return [
        StageSpec(
            patch_size=7,
            patch_stride=4,
            patch_padding=2,
            embed_dim=dims[0],
            depth=depths[0],
            num_heads=heads[0],
            drop_path_rate=drop_path_rates[0],
            with_cls_token=False,
        ),
        StageSpec(
            patch_size=3,
            patch_stride=2,
            patch_padding=1,
            embed_dim=dims[1],
            depth=depths[1],
            num_heads=heads[1],
            drop_path_rate=drop_path_rates[1],
            with_cls_token=False,
        ),
        StageSpec(
            patch_size=3,
            patch_stride=2,
            patch_padding=1,
            embed_dim=dims[2],
            depth=depths[2],
            num_heads=heads[2],
            drop_path_rate=drop_path_rates[2],
            with_cls_token=True,
        ),
    ]


def cvt_13(num_classes: int = 1000, in_channels: int = 3) -> CvT:
    """CvT-13, official 224x224 configuration (~20M parameters)."""
    stages = _standard_stages(
        dims=(64, 192, 384),
        heads=(1, 3, 6),
        depths=(1, 2, 10),
        drop_path_rates=(0.0, 0.0, 0.1),
    )
    return CvT(stages, in_channels=in_channels, num_classes=num_classes)


def cvt_21(num_classes: int = 1000, in_channels: int = 3) -> CvT:
    """CvT-21, official 224x224 configuration (~32M parameters)."""
    stages = _standard_stages(
        dims=(64, 192, 384),
        heads=(1, 3, 6),
        depths=(1, 4, 16),
        drop_path_rates=(0.0, 0.0, 0.1),
    )
    return CvT(stages, in_channels=in_channels, num_classes=num_classes)


def cvt_w24(num_classes: int = 1000, in_channels: int = 3) -> CvT:
    """CvT-W24, official wide 384x384 configuration (~277M parameters)."""
    stages = _standard_stages(
        dims=(192, 768, 1024),
        heads=(3, 12, 16),
        depths=(2, 2, 20),
        drop_path_rates=(0.0, 0.0, 0.3),
    )
    return CvT(stages, in_channels=in_channels, num_classes=num_classes)


if __name__ == "__main__":
    torch.manual_seed(0)

    model = cvt_13(num_classes=1000)
    model.eval()

    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        features, maps = model.forward_features(x, return_intermediates=True)
        logits = model.head(features)

    print("Stage feature maps:")
    for i, fmap in enumerate(maps, 1):
        print(f"  stage {i}: {tuple(fmap.shape)}")
    print("features:", tuple(features.shape))
    print("logits:  ", tuple(logits.shape))
    print("params:  ", f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")