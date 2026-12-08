"""Minimal stand-in for ``torch_cluster.fps`` (farthest point sampling), pure PyTorch.

Only PartCrafter's VAE encoder calls it, which inference does not use."""

import torch


def fps(src: torch.Tensor, batch: torch.Tensor | None = None, ratio: float = 0.5, random_start: bool = True):
    if batch is None:
        batch = torch.zeros(len(src), dtype=torch.long, device=src.device)
    out = []
    for b in torch.unique(batch):
        idx = torch.nonzero(batch == b).flatten()
        pts = src[idx]
        n = max(1, int(round(len(idx) * ratio)))
        sel = torch.empty(n, dtype=torch.long, device=src.device)
        dist = torch.full((len(idx),), float("inf"), device=src.device)
        cur = int(torch.randint(len(idx), (1,))) if random_start else 0
        for i in range(n):
            sel[i] = cur
            dist = torch.minimum(dist, ((pts - pts[cur]) ** 2).sum(-1))
            cur = int(torch.argmax(dist))
        out.append(idx[sel])
    return torch.cat(out)
