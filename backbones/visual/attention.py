import torch
from torch import Tensor, nn

from ...layers.common.norm import RMSNorm


class InternViTAttention(nn.Module):
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        qk_normalization: bool = True,
        attention_dropout: float = 0.0,
        projection_dropout: float = 0.0,
        norm_eps: float = 1e-6,
    ):
        super().__init__()
        if num_heads <= 0 or embed_dim <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(embed_dim, 3 * embed_dim, bias=qkv_bias)
        self.q_norm = RMSNorm(embed_dim, norm_eps) if qk_normalization else nn.Identity()
        self.k_norm = RMSNorm(embed_dim, norm_eps) if qk_normalization else nn.Identity()
        self.attn_drop = nn.Dropout(attention_dropout)
        self.proj = nn.Linear(embed_dim, embed_dim)
        self.proj_drop = nn.Dropout(projection_dropout)

    def forward(self, tokens: Tensor) -> Tensor:
        batch, length, width = tokens.shape
        q, k, v = self.qkv(tokens).chunk(3, dim=-1)
        head_shape = (batch, length, self.num_heads, self.head_dim)
        q = self.q_norm(q).reshape(head_shape).transpose(1, 2)
        k = self.k_norm(k).reshape(head_shape).transpose(1, 2)
        v = v.reshape(head_shape).transpose(1, 2)
        score_dtype = torch.float64 if v.dtype == torch.float64 else torch.float32
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            scores = (q.to(score_dtype) * self.scale) @ k.to(score_dtype).transpose(-2, -1)
            weights = scores.softmax(dim=-1).to(v.dtype)
        context = (self.attn_drop(weights) @ v).transpose(1, 2).reshape(batch, length, width)
        return self.proj_drop(self.proj(context))
