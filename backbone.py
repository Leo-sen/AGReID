from collections import OrderedDict
import math

import torch
from torch import nn
import torch.nn.functional as F


class LayerNorm(nn.LayerNorm):
    """Subclass torch's LayerNorm to handle fp16."""

    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.type(torch.float32))
        return ret.type(orig_type)


class QuickGELU(nn.Module):
    def forward(self, x: torch.Tensor):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model: int, n_head: int, attn_mask: torch.Tensor = None):
        super().__init__()

        self.attn = nn.MultiheadAttention(d_model, n_head)
        self.ln_1 = LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("c_proj", nn.Linear(d_model * 4, d_model))
        ]))
        self.ln_2 = LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x: torch.Tensor):
        self.attn_mask = self.attn_mask.to(dtype=x.dtype, device=x.device) if self.attn_mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=self.attn_mask)[0]

    def forward(self, x: torch.Tensor):
        x = x + self.attention(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class Transformer(nn.Module):
    def __init__(self, width: int, layers: int, heads: int, attn_mask: torch.Tensor = None):
        super().__init__()
        self.width = width
        self.layers = layers
        self.resblocks = nn.Sequential(*[ResidualAttentionBlock(width, heads, attn_mask) for _ in range(layers)])

    def forward(self, x: torch.Tensor):
        return self.resblocks(x)


class VisualEncoder(nn.Module):
    """The one-CLS-token CLIP ViT used by the Ours visual baseline."""

    def __init__(self, size, patch_size, stride, width, layers):
        super().__init__()
        self.patch_size = patch_size
        self.stride = stride
        self.width = width
        self.grid = tuple((length - patch_size) // stride + 1 for length in size)
        if min(self.grid) < 1 or min(size) < stride:
            raise ValueError("Image size is too small for the visual patch grid")
        self.conv1 = nn.Conv2d(3, width, patch_size, stride, bias=False)
        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(
            scale * torch.randn(1 + math.prod(self.grid), width))
        self.ln_pre = LayerNorm(width)
        self.transformer = Transformer(width, layers, width // 64)
        self.ln_post = LayerNorm(width)

    def forward(self, images):
        patches = self.conv1(images).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(patches).expand(images.shape[0], 1, -1)
        tokens = torch.cat((cls, patches), dim=1)
        tokens = self.ln_pre(tokens + self.positional_embedding.to(tokens))
        return self.ln_post(self.transformer(tokens.transpose(0, 1)).transpose(0, 1))

    @classmethod
    def from_clip(cls, path, size, stride):
        try:
            state = torch.jit.load(str(path), map_location="cpu").state_dict()
        except RuntimeError:
            state = torch.load(path, map_location="cpu", weights_only=True)
        visual = {name.removeprefix("visual."): tensor for name, tensor in state.items()
                  if name.startswith("visual.") and name != "visual.proj"}
        width, _, patch_size, _ = visual["conv1.weight"].shape
        layers = sum(name.endswith(".attn.in_proj_weight") for name in visual)
        model = cls(size, patch_size, stride, width, layers)
        positions = visual["positional_embedding"].float()
        old_size = math.isqrt(len(positions) - 1)
        grid = positions[1:].T.reshape(1, width, old_size, old_size)
        grid = F.interpolate(grid, size=model.grid, mode="bilinear", align_corners=False)
        visual["positional_embedding"] = torch.cat(
            (positions[:1], grid.flatten(2).squeeze(0).T))
        model.load_state_dict(visual)
        return model
