"""Stand-in for ``torchmcubes.marching_cubes`` using scikit-image (CPU).

Same contract as torchmcubes: ``marching_cubes(volume, threshold) -> (verts, faces)`` with
vertices in (x, y, z) = (dim2, dim1, dim0) voxel units, as TripoSR expects."""

import numpy as np
import torch
from skimage import measure


def marching_cubes(volume: torch.Tensor, threshold: float = 0.0):
    vol = volume.detach().float().cpu().numpy()
    try:
        verts, faces, _, _ = measure.marching_cubes(vol, level=threshold)
    except (ValueError, RuntimeError):  # level outside the volume's range: empty mesh
        return torch.zeros((0, 3)), torch.zeros((0, 3), dtype=torch.long)
    verts = verts[:, ::-1].copy()  # skimage gives (dim0, dim1, dim2)
    return torch.from_numpy(verts.astype(np.float32)), torch.from_numpy(faces[:, ::-1].astype(np.int64).copy())
