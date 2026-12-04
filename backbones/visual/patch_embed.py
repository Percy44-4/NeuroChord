from numbers import Integral

from torch import Tensor, nn


def _size_pair(size, name: str, *, minimum: int = 1) -> tuple[int, int]:
    if isinstance(size, Integral):
        size = (size, size)
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError(f"{name} must be an integer or a pair of integers")
    if any(not isinstance(n, Integral) or isinstance(n, bool) or n < minimum for n in size):
        raise ValueError(f"{name} dimensions must be integers >= {minimum}")
    return int(size[0]), int(size[1])


class PatchEmbedding(nn.Module):
    def __init__(self, image_size, patch_size, in_channels: int, embed_dim: int, *, stride=None, padding=0):
        super().__init__()
        if any(not isinstance(n, Integral) or isinstance(n, bool) or n < 1 for n in (in_channels, embed_dim)):
            raise ValueError("in_channels and embed_dim must be positive integers")
        self.image_size = _size_pair(image_size, "image_size")
        self.patch_size = _size_pair(patch_size, "patch_size")
        self.stride = self.patch_size if stride is None else _size_pair(stride, "stride")
        self.padding = _size_pair(padding, "padding", minimum=0)
        self.grid_size = self._grid_for(*self.image_size)
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(in_channels, embed_dim, self.patch_size, stride=self.stride, padding=self.padding)

    def _grid_for(self, height: int, width: int) -> tuple[int, int]:
        ph, pw = self.patch_size
        sh, sw = self.stride
        pad_h, pad_w = self.padding
        dh, dw = height + 2 * pad_h - ph, width + 2 * pad_w - pw
        if height <= 0 or width <= 0 or dh < 0 or dw < 0:
            raise ValueError("image dimensions must be positive and each padded dimension must fit a patch")
        if dh % sh or dw % sw:
            raise ValueError("patch stride must tile the padded image exactly, without discarding border pixels")
        if (dh > 0 and sh > ph) or (dw > 0 and sw > pw):
            raise ValueError("patch stride leaves gaps between patches")
        return dh // sh + 1, dw // sw + 1

    def forward(self, images: Tensor) -> tuple[Tensor, tuple[int, int]]:
        if not isinstance(images, Tensor) or not images.is_floating_point():
            raise TypeError("expected a real floating-point image tensor")
        if images.ndim != 4 or images.shape[0] == 0 or images.shape[1] != self.proj.in_channels:
            raise ValueError(f"expected a nonempty image batch shaped [batch, {self.proj.in_channels}, height, width]")
        grid = self._grid_for(*images.shape[-2:])
        if images.device != self.proj.weight.device:
            raise ValueError('images and patch projection must share a device')
        feature_map = self.proj(images.to(dtype=self.proj.weight.dtype))
        return feature_map.flatten(2).transpose(1, 2), grid
