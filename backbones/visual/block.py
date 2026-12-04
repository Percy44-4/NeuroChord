from torch import Tensor, nn

from ...config import VisualBackboneConfig
from ...layers.common.drop_path import DropPath
from ...layers.common.init import layer_scale
from ...layers.common.mlp import FeedForward
from ...layers.common.norm import RMSNorm
from .attention import InternViTAttention


class InternViTBlock(nn.Module):
    def __init__(self, config: VisualBackboneConfig, drop_path: float = 0.0):
        super().__init__()
        width = config.embed_dim
        norm_cls = RMSNorm if config.use_rms_norm else nn.LayerNorm
        self.norm1 = norm_cls(width, config.norm_eps)
        self.norm2 = norm_cls(width, config.norm_eps)
        self.attn = InternViTAttention(
            width,
            config.num_heads,
            qkv_bias=config.qkv_bias,
            qk_normalization=config.qk_normalization,
            attention_dropout=config.attention_dropout,
            projection_dropout=config.projection_dropout,
            norm_eps=config.norm_eps,
        )
        self.mlp = FeedForward(width, int(width * config.mlp_ratio), dropout=config.projection_dropout)
        self.ls1 = layer_scale(width, config.layer_scale_init)
        self.ls2 = layer_scale(width, config.layer_scale_init)
        self.drop_path = DropPath(drop_path)

    def forward(self, tokens: Tensor) -> Tensor:
        attention = self.attn(self.norm1(tokens))
        tokens = tokens + self.drop_path(attention * self.ls1.to(attention.dtype))
        update = self.mlp(self.norm2(tokens))
        return tokens + self.drop_path(update * self.ls2.to(update.dtype))
