import torch
import torch.nn as nn
import math
from typing import Callable
from timm.models.vision_transformer import Mlp


class QueryBlock(torch.nn.Module):
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, dropout=0.0):
        super().__init__()
        
        self.norm_q = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm_k = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)

        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, dropout=dropout, batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        self.mlp = Mlp(
            in_features=hidden_size,
            hidden_features=mlp_hidden_dim,
            act_layer=approx_gelu,
            drop=0,
        )

    def forward(self, queries, x, key_padding_mask=None):
        queries = self.norm_q(queries)
        x = self.norm_k(x)
        attn_output, _ = self.cross_attn(
            queries, x, x, key_padding_mask=key_padding_mask
        )
        queries = queries + self.dropout(attn_output)
        queries = self.norm1(queries)

        queries = queries + self.dropout(self.mlp(queries))

        return queries


class RQA(torch.nn.Module):
    def __init__(
        self,
        num_queries,
        hidden_size,
        num_blocks=1,
        num_heads=16,
        mlp_ratio=4.0,
        dropout=0.0,
    ):
        super().__init__()
        self.num_queries = num_queries
        self.hidden_size = hidden_size
        self.query_token = nn.Parameter(torch.zeros(num_queries, hidden_size))
        nn.init.normal_(self.query_token, std=1 / math.sqrt(hidden_size))

        self.query_blocks = nn.ModuleList(
            [
                QueryBlock(hidden_size, num_heads, mlp_ratio, dropout)
                for _ in range(num_blocks)
            ]
        )

    def init_weights(self):
        pass
    
    def forward(
        self, 
        inputs, 
        llm_model, 
        prepare_forward_input: Callable,
    ):

        input_ids = inputs.get("input_ids", None)
        bsz = inputs["inputs_embeds"].shape[0]

        q = self.query_token[None].expand(bsz, self.num_queries, -1)

        for query_block in self.query_blocks:
            q = query_block(
                q, inputs["inputs_embeds"], ~(inputs["attention_mask"].bool())
            )

        inputs = prepare_forward_input(
            x=q,
            inputs_embeds=inputs["inputs_embeds"],
            attention_mask=inputs["attention_mask"],
        )

        q = llm_model(**inputs, return_dict=True).last_hidden_state[
            :, -self.num_queries :
        ]
        return q
