from dataclasses import dataclass

import torch
from torch import Tensor, nn
import einops

from .modules.flux_layers import (
    DoubleStreamBlock,
    SingleStreamBlock,
    EmbedND,
    LastLayer,
    MLPEmbedder,
    TimestepEmbedding,
)



class Flux(nn.Module):
    _no_split_modules = ["DoubleStreamBlock", "SingleStreamBlock"]

    def __init__(
        self,
        in_channels=64,
        vec_in_dim=768,
        context_in_dim=4096,
        hidden_size=3072,
        mlp_ratio=4.0,
        num_heads=24,
        depth=19,
        depth_single_blocks=38,
        axes_dim=[16, 56, 56],
        theta=10000,
        qkv_bias=True,
        guidance_embed=False,
        use_swiglu=False,
        factor=2,
        patch_size=1,
    ):
        super().__init__()
        hidden_size = hidden_size // factor
        axes_dim = [axes_dim[0] // factor, axes_dim[1] // factor, axes_dim[2] // factor]
        self.use_gradient_checkpointing = False
        self._gradient_checkpointing_func = None
        self.depth = depth
        self.depth_single_blocks = depth_single_blocks

        self.in_channels = in_channels
        self.out_channels = self.in_channels
        self.patch_size = patch_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        pe_dim = self.hidden_size // self.num_heads

        self.context_in_dim = context_in_dim

        self.pe_embedder = EmbedND(dim=pe_dim, theta=theta, axes_dim=axes_dim)
        self.img_in = nn.Linear(self.in_channels * self.patch_size * self.patch_size, self.hidden_size, bias=True)

        self.guidance_embed = guidance_embed

        from .modules.swiglu_ffn import SwiGLUFFN
        self.time_in = SwiGLUFFN(in_features=256, hidden_features=self.hidden_size, out_features=self.hidden_size)

        self.guidance_in = (
            MLPEmbedder(in_dim=256, hidden_dim=self.hidden_size)
            if self.guidance_embed
            else nn.Identity()
        )

        self.txt_in = nn.Linear(self.context_in_dim, self.hidden_size)
        self.timestep_embedder = TimestepEmbedding(
            dim=256, max_period=10_000, time_factor=1_000.0
        )

        self.timestep_embedder_extra = TimestepEmbedding(
            dim=256, max_period=10_000, time_factor=1_000.0
        )

        self.double_blocks = nn.ModuleList(
            [
                DoubleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    use_swiglu=use_swiglu,
                )
                for _ in range(depth)
            ]
        )

        self.single_blocks = nn.ModuleList(
            [
                SingleStreamBlock(
                    self.hidden_size,
                    self.num_heads,
                    mlp_ratio=mlp_ratio,
                    use_swiglu=use_swiglu,
                )
                for _ in range(depth_single_blocks)
            ]
        )

        
        self.final_layer = LastLayer(self.hidden_size, self.patch_size, self.out_channels)

    def forward(
        self,
        hidden_states: Tensor,  # img: Tensor,
        encoder_hidden_states: Tensor,  # txt: Tensor,
        img_ids: Tensor,
        txt_ids: Tensor,
        timesteps: Tensor,
        pooled_projections: (
            Tensor | None
        ) = None,
        guidance: Tensor | None = None,
        attention_mask: Tensor | None = None,
    ) -> Tensor:
        if attention_mask is not None:
            attn_mask_size = hidden_states.shape[:2]
            length = attention_mask.shape[1] + attn_mask_size[1]

            attention_mask = (
                torch.cat(
                    (
                        attention_mask,
                        attention_mask.new_ones(size=attn_mask_size),
                    ),
                    dim=1,
                )
                .unsqueeze(1)
                .unsqueeze(1)
                .expand(-1, self.num_heads, length, -1)
            )
            
        hidden_states = self.img_in(hidden_states)

        vec = self.time_in(self.timestep_embedder(timesteps) + self.timestep_embedder_extra(timesteps))
        if self.guidance_embed:
            vec = vec + self.guidance_in(self.timestep_embedder(guidance))

        if pooled_projections is not None:
            vec = vec + self.vector_in(pooled_projections)
        encoder_hidden_states = self.txt_in(encoder_hidden_states)

        ids = torch.cat((txt_ids, img_ids), dim=1)
        pe = self.pe_embedder(ids)
        
        if self.use_gradient_checkpointing:
            for double_block in self.double_blocks:
                hidden_states, encoder_hidden_states = (
                    self._gradient_checkpointing_func(
                        double_block,
                        hidden_states,
                        encoder_hidden_states,
                        vec,
                        pe,
                        attention_mask,
                    )
                )

            hidden_states = torch.cat((encoder_hidden_states, hidden_states), 1)
            for single_block in self.single_blocks:
                hidden_states = self._gradient_checkpointing_func(
                    single_block,
                    hidden_states,
                    vec,
                    pe,
                    attention_mask,
                )
        else:
            for block in self.double_blocks:
                hidden_states, encoder_hidden_states = block(
                    img=hidden_states,
                    txt=encoder_hidden_states,
                    vec=vec,
                    pe=pe,
                    attention_mask=attention_mask,
                )
            hidden_states = torch.cat((encoder_hidden_states, hidden_states), 1)
            for block in self.single_blocks:
                hidden_states = block(
                    hidden_states, vec=vec, pe=pe, attention_mask=attention_mask
                )         
        
        b, s, c = encoder_hidden_states.shape
        hidden_states = hidden_states[:, s:, ...]

        hidden_states = self.final_layer(hidden_states, vec)
        
        return hidden_states

    def train(self, mode: bool = True):
        super().train(mode)
        return self


    def patchify(self, img):
        bs, c, h, w = img.shape
        img = einops.rearrange(
            img, "b c (h ph) (w pw) -> b (h w) (c ph pw)", 
            ph=self.patch_size, 
            pw=self.patch_size
        )
        h = h // self.patch_size
        w = w // self.patch_size

        img_ids = torch.zeros(h, w, 3)
        img_ids[..., 1] = img_ids[..., 1] + torch.arange(h)[:, None]
        img_ids[..., 2] = img_ids[..., 2] + torch.arange(w)[None, :]
        img_ids = einops.repeat(img_ids, "h w c -> b (h w) c", b=bs)

        return img, img_ids



def FLUX_1600M(**kwargs):
    # 1.6B
    return Flux(
        depth=10,
        depth_single_blocks=20,
        factor=2,
        **kwargs,
    )





FLUX_models = {
    "krea_stable_1.6B": FLUX_1600M,
}
