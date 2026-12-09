"""Bridge B2.2: face neighbors from element geometry alone, for the probes.

``geometric_neighbors`` builds the contract's ``neighbors`` and
``neighbor_wrap`` arrays from ``centroid``, ``h``, the domain and
``periodic``, by a search over every pair of elements. It reads no face list
and no element id of any solver, so a neighbor array that a backend built
from its own face lists can be compared with it entry for entry.

The test is the one the solver contract v2 states (section 5.6, M5). For an
element p, a face on one axis with s = -1 on its minimum side and +1 on its
maximum, and another element q, along that axis

    delta = c_q - c_p - s * (h_p + h_q) / 2

is 0 when q is adjacent and -s * L when q is adjacent through the periodic
wrap, L being the domain's extent on the axis. Along the face the two must
overlap: their centroids differ by at most |h_p - h_q| / 2. A neighbor at the
same size or larger goes in slot 0; smaller neighbors go in the slot of the
half they cover, 0 the lower.

It assumes two dimensions, axis-aligned rectangles that tile the domain, and
neighbors within a factor of two in size. Anything else raises.
"""

import numpy as np


def geometric_neighbors(centroid, h, lo, hi, periodic, rtol=1e-9):
    """The neighbor arrays of a 2D mesh, from its geometry.

    Args:
        centroid: Element centers, (n, 2).
        h: Element extents along x and y, (n, 2).
        lo: The domain's lower corner, (2,).
        hi: The domain's upper corner, (2,).
        periodic: Whether each axis is periodic, (2,).
        rtol: Tolerance on a coordinate, as a fraction of the domain's extent.

    Returns:
        ``neighbors``, (n, 4, 2) int32 with -1 for absent, and
        ``neighbor_wrap``, (n, 4) bool.

    Raises:
        ValueError: If a face has more neighbors than slots, two neighbors
            for one slot, or neighbors some of which are across the wrap and
            some not.
    """
    c = np.asarray(centroid, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    n = c.shape[0]
    if c.shape != (n, 2) or h.shape != (n, 2):
        raise ValueError(f"centroid and h must both be (n, 2); they are {c.shape} and {h.shape}")
    extent = np.asarray(hi, dtype=np.float64) - np.asarray(lo, dtype=np.float64)
    tol = rtol * extent

    neighbors = np.full((n, 4, 2), -1, dtype=np.int32)
    wrap = np.zeros((n, 4), dtype=bool)
    others = np.arange(n)
    for p in range(n):
        for face in range(4):
            axis, side = divmod(face, 2)
            t = 1 - axis
            s = 2 * side - 1
            delta = c[:, axis] - c[p, axis] - s * (h[p, axis] + h[:, axis]) / 2
            overlap = np.abs(c[:, t] - c[p, t]) <= np.abs(h[p, t] - h[:, t]) / 2 + tol[t]
            adjacent = overlap & (np.abs(delta) <= tol[axis]) & (others != p)
            across = overlap & bool(periodic[axis]) & (np.abs(delta + s * extent[axis]) <= tol[axis]) & (others != p)
            found = np.flatnonzero(adjacent | across)
            if found.size == 0:
                continue
            if across[found].any() != across[found].all():
                raise ValueError(f"element {p}, face {face}: neighbors {found.tolist()} are on both sides of the wrap")
            wrap[p, face] = bool(across[found[0]])
            for q in found:
                finer = h[q, t] < h[p, t] - tol[t]
                slot = int(finer and c[q, t] > c[p, t])
                if neighbors[p, face, slot] >= 0:
                    raise ValueError(
                        f"element {p}, face {face}, slot {slot}: both {int(neighbors[p, face, slot])} and {int(q)}"
                    )
                neighbors[p, face, slot] = q
            if found.size > 2:
                raise ValueError(f"element {p}, face {face}: {found.size} neighbors for two slots")
    return neighbors, wrap
