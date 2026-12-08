import math
import random

import torch
import torch.nn.functional as F


def tracked_erasure(images, probability, patch_size, stride, *, rng=random, generator=None,
                    min_area=0.02, max_area=1 / 3):
    """Apply at most one rectangle per image and return exact patch fractions."""
    corrupted = images.clone()
    batch, _, height, width = images.shape
    mask = torch.zeros((batch, 1, height, width), device=images.device)
    for index in range(batch):
        if rng.random() >= probability:
            continue
        for _ in range(10):
            area = rng.uniform(min_area, max_area) * height * width
            aspect = math.exp(rng.uniform(math.log(0.3), math.log(3.33)))
            h, w = round(math.sqrt(area * aspect)), round(math.sqrt(area / aspect))
            if 0 < h < height and 0 < w < width:
                top = rng.randint(0, height - h)
                left = rng.randint(0, width - w)
                region = corrupted[index, :, top:top + h, left:left + w]
                region.copy_(torch.randn(region.shape, device=region.device,
                                         dtype=region.dtype, generator=generator))
                mask[index, :, top:top + h, left:left + w] = 1
                break
    fractions = F.avg_pool2d(mask, kernel_size=patch_size, stride=stride).flatten(1)
    return corrupted, fractions
