import math
from dataclasses import dataclass

from regex import L, T
import torch
from einops import rearrange
from torch import Tensor, nn

class SiLUMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, bias=True):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = nn.SiLU()

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        return down_proj


class GeLUMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, bias=True):
        super().__init__()

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=bias)
        self.act_fn = nn.GELU(approximate="tanh")

    def forward(self, x):
        down_proj = self.down_proj(self.act_fn(self.up_proj(x)))
        return down_proj

def attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    pe: Tensor,
    mask: Tensor | None = None,
    scale: float | None = None,
) -> Tensor:
    q, k = apply_rope(q, k, pe)
    x = torch.nn.functional.scaled_dot_product_attention(
        q,
        k,
        v,
        scale=scale,
        attn_mask=mask,
    )
    x = rearrange(x, "B H L D -> B L (H D)")

    return x


class RMSNorm(torch.nn.Module):
    """Root Mean Square Normalization (RMSNorm) Layer

    A lightweight normalization variant that omits learnable parameters,
    showing comparable performance to LayerNorm with reduced computation.
    Reference: https://arxiv.org/abs/1910.07467

    Args:
        dim: Feature dimension of input tensor
        eps: Small constant for numerical stability (default: 1e-6)
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def _norm(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self._norm(x.float()).type_as(x)
        return output


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    assert dim % 2 == 0

    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    omega = 1.0 / ((theta) ** scale)

    out = torch.einsum("...n,d->...nd", pos, omega)
    out = torch.stack(
        [torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1
    )
    out = rearrange(out, "b n d (i j) -> b n d i j", i=2, j=2)
    return out.float()


def apply_rope(xq: Tensor, xk: Tensor, freqs_cis: Tensor) -> tuple[Tensor, Tensor]:
    xq_ = xq.float().reshape(*xq.shape[:-1], -1, 1, 2)
    xk_ = xk.float().reshape(*xk.shape[:-1], -1, 1, 2)
    
    xq_out = (
        freqs_cis[..., 0].float() * xq_[..., 0]
        + freqs_cis[..., 1].float() * xq_[..., 1]
    )
    xk_out = (
        freqs_cis[..., 0].float() * xk_[..., 0]
        + freqs_cis[..., 1].float() * xk_[..., 1]
    )
    return xq_out.reshape(*xq.shape).type_as(xq), xk_out.reshape(*xk.shape).type_as(xk)


class EmbedND(nn.Module):
    def __init__(self, dim: int, theta: int, axes_dim: list[int]):
        super().__init__()
        self.dim = dim
        self.theta = theta
        self.axes_dim = axes_dim

    def forward(self, ids: Tensor) -> Tensor:
        n_axes = ids.shape[-1]
        emb = torch.cat(
            [rope(ids[..., i], self.axes_dim[i], self.theta) for i in range(n_axes)],
            dim=-3,
        )
        return emb.unsqueeze(1)


class TimestepEmbedding(nn.Module):
    def __init__(
        self,
        dim,
        max_period: int = 10_000,
        time_factor: float = 1_000.0,
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        half = dim // 2
        max_period = max_period
        freqs = torch.exp(
            -math.log(max_period)
            * torch.arange(half, dtype=torch.float32, device=device)
            / half
        )
        self.register_buffer("freqs", freqs, persistent=False)
        self.time_factor = time_factor
        self.dim = dim

    def forward(self, t: torch.Tensor):
        t = t * self.time_factor

        args = t[:, None] * self.freqs
        sin, cos = torch.sin(args), torch.cos(args)
        emb = torch.cat((cos, sin), dim=-1)
        return emb



def timestep_embedding(t: Tensor, dim, max_period=10000, time_factor: float = 1000.0):
    t = time_factor * t
    half = dim // 2
    freqs = torch.exp(
        -math.log(max_period)
        * torch.arange(start=0, end=half, dtype=torch.float32)
        / half
    ).to(t.device)

    args = t[:, None].float() * freqs[None]
    embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
    if torch.is_floating_point(t):
        embedding = embedding.to(t)
    return embedding


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=True)
        self.silu = nn.SiLU()
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(
            self.silu(self.in_layer(x.to(self.in_layer.weight.dtype)))
        )


class QKNorm(torch.nn.Module):
    def __init__(self, dim: int, use_rmsnorm: bool = True, eps: float = 1e-6):
        super().__init__()
        self.query_norm = RMSNorm(dim, eps=eps) if use_rmsnorm else nn.Identity()
        self.key_norm = RMSNorm(dim, eps=eps) if use_rmsnorm else nn.Identity()

    def forward(self, q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
        q = self.query_norm(q)
        k = self.key_norm(k)
        return q.to(v), k.to(v)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int = 8, qkv_bias: bool = False):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.norm = QKNorm(head_dim)
        self.proj = nn.Linear(dim, dim)

    def forward():
        pass


@dataclass
class ModulationOut:
    shift: Tensor
    scale: Tensor
    gate: Tensor


class Modulation(nn.Module):
    def __init__(self, dim: int, double: bool):
        super().__init__()
        self.is_double = double
        self.multiplier = 6 if double else 3
        self.lin = nn.Linear(dim, self.multiplier * dim, bias=True)

    def forward(self, vec: Tensor) -> tuple[ModulationOut, ModulationOut | None]:
        out = self.lin(nn.functional.silu(vec))[:, None, :].chunk(
            self.multiplier, dim=-1
        )
        return (
            ModulationOut(*out[:3]),
            ModulationOut(*out[3:]) if self.is_double else None,
        )


class DoubleStreamBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        qkv_bias: bool = False,
        use_rmsnorm: bool = True,
        use_swiglu: bool = False,
    ):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads

        self.img_mod = Modulation(hidden_size, double=True)
        self.img_norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.img_attn = SelfAttention(
            dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias
        )

        self.img_norm2 = RMSNorm(hidden_size, eps=1e-6)
        
        # orginal hardcoded use_swiglu=False
        if use_swiglu:
            self.img_mlp = SiLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)
        else:
            self.img_mlp = GeLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)

        self.txt_mod = Modulation(hidden_size, double=True)
        self.txt_norm1 = RMSNorm(hidden_size, eps=1e-6)
        self.txt_attn = SelfAttention(
            dim=hidden_size, num_heads=num_heads, qkv_bias=qkv_bias
        )

        self.txt_norm2 = RMSNorm(hidden_size, eps=1e-6)
        
        if use_swiglu:
            self.txt_mlp = SiLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)
        else:
            self.txt_mlp = GeLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)

    def forward(
        self,
        img: Tensor,
        txt: Tensor,
        vec: Tensor,
        pe: Tensor,
        attention_mask: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        img_mod1, img_mod2 = self.img_mod(vec)
        txt_mod1, txt_mod2 = self.txt_mod(vec)

        # prepare image for attention
        img_modulated = self.img_norm1(img)
        img_modulated = (1 + img_mod1.scale) * img_modulated + img_mod1.shift
        img_qkv = self.img_attn.qkv(img_modulated)
        img_q, img_k, img_v = rearrange(
            img_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads, D=self.head_dim
        )
        img_q, img_k = self.img_attn.norm(img_q, img_k, img_v)

        # prepare txt for attention
        txt_modulated = self.txt_norm1(txt)
        txt_modulated = (1 + txt_mod1.scale) * txt_modulated + txt_mod1.shift
        txt_qkv = self.txt_attn.qkv(txt_modulated)
        txt_q, txt_k, txt_v = rearrange(
            txt_qkv, "B L (K H D) -> K B H L D", K=3, H=self.num_heads, D=self.head_dim
        )
        txt_q, txt_k = self.txt_attn.norm(txt_q, txt_k, txt_v)

        # run actual attention
        q = torch.cat((txt_q, img_q), dim=2)
        k = torch.cat((txt_k, img_k), dim=2)
        v = torch.cat((txt_v, img_v), dim=2)

        b, h, l, d = q.shape
        attn1 = attention(q, k, v, pe=pe, mask=attention_mask)
        txt_attn, img_attn = attn1[:, : txt.shape[1]], attn1[:, txt.shape[1] :]

        # calculate the img bloks
        img = img + img_mod1.gate * self.img_attn.proj(img_attn)
        img = img + img_mod2.gate * self.img_mlp(
            (1 + img_mod2.scale) * self.img_norm2(img) + img_mod2.shift
        )

        # calculate the txt bloks
        txt = txt + txt_mod1.gate * self.txt_attn.proj(txt_attn)
        txt = txt + txt_mod2.gate * self.txt_mlp(
            (1 + txt_mod2.scale) * self.txt_norm2(txt) + txt_mod2.shift
        )
        return img, txt


class SingleStreamBlock(nn.Module):
    """
    A DiT block with parallel linear layers as described in
    https://arxiv.org/abs/2302.05442 and adapted modulation interface.
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_scale: float | None = None,
        use_rmsnorm: bool = True,
        use_swiglu: bool = False,
    ):
        super().__init__()
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        self.hidden_dim = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = qk_scale or self.head_dim**-0.5

        # qkv and proj
        self.qkv = nn.Linear(hidden_size, hidden_size * 3)
        self.proj = nn.Linear(hidden_size, hidden_size, bias=False)

        
        if use_swiglu:
            self.mlp = SiLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)
        else:
            self.mlp = GeLUMLP(hidden_size=hidden_size, intermediate_size=mlp_hidden_dim)

        self.norm = QKNorm(self.head_dim, use_rmsnorm=use_rmsnorm)

        self.hidden_size = hidden_size
        self.pre_norm = RMSNorm(hidden_size, eps=1e-6)

        self.modulation = Modulation(hidden_size, double=False)

    def forward(
        self,
        x: Tensor,
        vec: Tensor,
        pe: Tensor,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        mod, _ = self.modulation(vec)
        x_mod = (1 + mod.scale) * self.pre_norm(x) + mod.shift
        q, k, v = rearrange(
            self.qkv(x_mod), "B L (K H D) -> K B H L D", K=3, H=self.num_heads
        )
        q, k = self.norm(q, k, v)
        # compute attention
        attn_1 = attention(q, k, v, pe=pe, mask=attention_mask)
        # compute activation in mlp stream, cat again and run second linear layer
        output = self.proj(attn_1) + self.mlp(x_mod)
        output = x + mod.gate * output
        return output
    
    def check_nan(self, x: Tensor, name: str):
        if torch.isnan(x).any():
            print(f"nan in {name}")
        return 


class LastLayer(nn.Module):
    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = RMSNorm(hidden_size, eps=1e-6)
        self.linear = nn.Linear(
            hidden_size, patch_size * patch_size * out_channels, bias=True
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(hidden_size, 2 * hidden_size, bias=True)
        )

    def forward(self, x: Tensor, vec: Tensor) -> Tensor:
        shift, scale = self.adaLN_modulation(vec).chunk(2, dim=1)
        x = (1 + scale[:, None, :]) * self.norm_final(x) + shift[:, None, :]
        x = self.linear(x)
        return x
