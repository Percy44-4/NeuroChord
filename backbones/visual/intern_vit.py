from collections.abc import Iterable, Mapping
from numbers import Integral

from torch import Tensor, nn

from ...config import VisualBackboneConfig
from ...layers.common.norm import RMSNorm
from .block import InternViTBlock
from .patch_embed import PatchEmbedding
from .pos_embed import InterpolatedPositionEmbedding


def _layer_indices(indices: Iterable[int], depth: int) -> tuple[int, ...]:
    indices = tuple(indices)
    if not indices:
        raise ValueError("at least one layer index is required")
    for i in indices:
        if not isinstance(i, Integral) or isinstance(i, bool) or not 0 <= i < depth:
            raise ValueError(f"layer index {i!r} must be an integer in [0, {depth})")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate tap indices are not allowed")
    return tuple(int(i) for i in indices)


class InternViTBackbone(nn.Module):
    def __init__(self, config: VisualBackboneConfig):
        super().__init__()
        if config.depth < 1:
            raise ValueError("depth must be positive")
        self.config = config
        self.frozen = config.freeze
        self.patch_embed = PatchEmbedding(config.image_size, config.patch_size, config.in_channels, config.embed_dim)
        self.pos_embed = InterpolatedPositionEmbedding(
            self.patch_embed.num_patches, config.embed_dim, self.patch_embed.grid_size
        )
        self.blocks = nn.ModuleList(
            InternViTBlock(config, config.drop_path_rate * i / max(config.depth - 1, 1))
            for i in range(config.depth)
        )
        norm_cls = RMSNorm if config.use_rms_norm else nn.LayerNorm
        self.norm = norm_cls(config.embed_dim, config.norm_eps)
        if self.frozen:
            self.requires_grad_(False)
            self.train(False)

    def train(self, mode: bool = True):
        return super().train(False if self.frozen else mode)

    def load_internvit_weights(self, mapping: Mapping[str, Tensor]) -> None:
        if not isinstance(mapping, Mapping) or not all(isinstance(key, str) for key in mapping):
            raise TypeError("expected a mapping from InternViT parameter names to tensors")
        targets = {
            "embeddings.class_embedding": "pos_embed.cls_token",
            "embeddings.position_embedding": "pos_embed.pos_embed",
            "embeddings.patch_embedding.weight": "patch_embed.proj.weight",
            "embeddings.patch_embedding.bias": "patch_embed.proj.bias",
        }
        for i, block in enumerate(self.blocks):
            source = f"encoder.layers.{i}."
            target = f"blocks.{i}."
            for name in ("ls1", "ls2"):
                targets[source + name] = target + name
            modules = {name: name for name in ("norm1", "norm2", "attn.qkv", "attn.q_norm", "attn.k_norm", "attn.proj")}
            projections = [name for name, module in block.mlp.named_modules() if isinstance(module, nn.Linear)]
            if len(projections) != 2:
                raise RuntimeError("InternViT requires two feed-forward projections per block")
            for j, name in enumerate(projections, start=1):
                modules[f"mlp.fc{j}"] = f"mlp.{name}"
            for upstream, local in modules.items():
                for field in block.get_submodule(local).state_dict():
                    targets[f"{source}{upstream}.{field}"] = f"{target}{local}.{field}"

        state = self.state_dict()
        encoder_keys = {key for key in state if not key.startswith("norm.")}
        if set(targets.values()) != encoder_keys or len(targets) != len(encoder_keys):
            raise RuntimeError("InternViT parameter map does not cover the local backbone exactly once")
        missing = targets.keys() - mapping.keys()
        unexpected = mapping.keys() - targets.keys()
        if missing or unexpected:
            raise ValueError(f"invalid InternViT keys: missing={sorted(missing)}, unexpected={sorted(unexpected)}")
        for upstream, local in targets.items():
            value = mapping[upstream]
            if not isinstance(value, Tensor):
                raise TypeError(f"{upstream} must be a tensor")
            if value.shape != state[local].shape:
                raise ValueError(f"{upstream}: expected shape {tuple(state[local].shape)}, got {tuple(value.shape)}")
            state[local] = value
        self.load_state_dict(state, strict=True)

    def forward_layers(
        self, images: Tensor, layer_indices: Iterable[int]
    ) -> tuple[list[Tensor], list[tuple[int, int]]]:
        indices = _layer_indices(layer_indices, len(self.blocks))
        requested = set(indices)
        stop = max(requested)
        tokens, grid = self.patch_embed(images)
        tokens = self.pos_embed(tokens, grid)
        taps = {}
        for i, block in enumerate(self.blocks):
            tokens = block(tokens)
            if i in requested:
                taps[i] = tokens[:, 1:]
            if i == stop:
                break
        return [taps[i] for i in indices], [grid] * len(indices)

    def forward(self, images: Tensor) -> Tensor:
        taps, _ = self.forward_layers(images, (len(self.blocks) - 1,))
        return self.norm(taps[0])
