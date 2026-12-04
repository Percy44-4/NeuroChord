import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ...layers.common.init import trunc_normal_
from ...layers.common.norm import accumulation_dtype
from .patch_embed import _size_pair


def build_2d_sincos_position_embedding(grid_size, embed_dim: int, *, include_cls: bool = False, device=None) -> Tensor:
    height, width = _size_pair(grid_size, "grid_size")
    if embed_dim <= 0 or embed_dim % 4:
        raise ValueError("embed_dim must be a positive multiple of four for 2D sine/cosine embeddings")
    quarter = embed_dim // 4
    frequency = 10000.0 ** (-torch.arange(quarter, dtype=torch.float32, device=device) / quarter)
    y = torch.arange(height, dtype=torch.float32, device=device)[:, None] * frequency
    x = torch.arange(width, dtype=torch.float32, device=device)[:, None] * frequency
    x = torch.cat((x.sin(), x.cos()), dim=-1).expand(height, -1, -1)
    y = torch.cat((y.sin(), y.cos()), dim=-1)[:, None, :].expand(-1, width, -1)
    positions = torch.cat((x, y), dim=-1).reshape(1, height * width, embed_dim)
    if include_cls:
        positions = torch.cat((positions.new_zeros((1, 1, embed_dim)), positions), dim=1)
    return positions


class InterpolatedPositionEmbedding(nn.Module):
    def __init__(self, num_patches: int, embed_dim: int, base_grid_size):
        super().__init__()
        self.base_grid_size = _size_pair(base_grid_size, "base_grid_size")
        if num_patches != self.base_grid_size[0] * self.base_grid_size[1]:
            raise ValueError("num_patches must match the area of base_grid_size")
        self.cls_token = nn.Parameter(torch.empty(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.empty(1, num_patches + 1, embed_dim))
        trunc_normal_(self.cls_token, std=0.02)
        trunc_normal_(self.pos_embed, std=0.02)

    def forward(self, tokens: Tensor, grid_size, mode: str = "bicubic") -> Tensor:
        height, width = _size_pair(grid_size, "grid_size")
        if tokens.ndim != 3 or tokens.shape[1:] != (height * width, self.pos_embed.shape[-1]):
            raise ValueError("patch tokens must match the requested grid and embedding width")
        if mode not in ("bicubic", "bilinear"):
            raise ValueError("mode must be bicubic or bilinear")
        positions = self.pos_embed
        if (height, width) != self.base_grid_size:
            patches = positions[:, 1:].transpose(1, 2).reshape(1, tokens.shape[-1], *self.base_grid_size)
            patches = F.interpolate(patches.to(accumulation_dtype(patches)), size=(height, width),
                                    mode=mode, align_corners=False)
            patches = patches.flatten(2).transpose(1, 2).to(tokens.dtype)
            positions = torch.cat((positions[:, :1].to(tokens.dtype), patches), dim=1)
        cls = self.cls_token.to(tokens.dtype).expand(tokens.shape[0], -1, -1)
        return torch.cat((cls, tokens), dim=1) + positions.to(tokens.dtype)
