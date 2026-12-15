"""Canonical, immutable-by-copy snapshots of numeric SDK frames."""
import numpy as np

def normalize_frame(frame):
    grid = np.asarray(frame)
    if grid.ndim not in (2, 3) or grid.size == 0 or not np.issubdtype(grid.dtype, np.integer):
        raise ValueError("expected a nonempty 2D or layered 3D integer grid")
    return grid.tolist()
