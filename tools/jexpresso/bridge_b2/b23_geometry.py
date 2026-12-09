"""Bridge B2.3: sibling families from element geometry alone, for the probes.

``geometric_family`` builds the contract's ``family`` array from ``level``,
``centroid``, ``h`` and the domain's lower corner. It reads no forest and no
element id of any solver, so a family array that a backend built from its
forest can be compared with it entry for entry.

An element at level 1 or above sits in one cell of the uniform grid of its
own level: column ``round((c_x - lo_x) / h_x - 0.5)`` and the row likewise.
Its parent cell is that column and row halved, and its child index is
``c = ix + 2 * iy``, each bit the column's or the row's parity (the solver
contract v2, section 5.2). Four elements of one level with one parent cell
are a family; their row holds their positions in child order.

It assumes two dimensions and axis-aligned rectangles on a uniform base
grid. Anything else raises.
"""

import numpy as np


def geometric_family(level, centroid, h, lo):
    """The family array of a 2D mesh on a uniform base, from its geometry.

    Args:
        level: Refinement levels, (n,).
        centroid: Element centers, (n, 2).
        h: Element extents along x and y, (n, 2).
        lo: The domain's lower corner, (2,).

    Returns:
        ``family``, (n, 4) int32: for an element whose three siblings are
        all elements, the four positions in child order; -1 in all four
        otherwise.

    Raises:
        ValueError: If a parent cell holds more than four elements of one
            level, or two with the same child index.
    """
    level = np.asarray(level)
    c = np.asarray(centroid, dtype=np.float64)
    h = np.asarray(h, dtype=np.float64)
    n = level.shape[0]
    if c.shape != (n, 2) or h.shape != (n, 2):
        raise ValueError(f"centroid and h must both be (n, 2); they are {c.shape} and {h.shape}")
    cell = np.rint((c - np.asarray(lo, dtype=np.float64)) / h - 0.5).astype(np.int64)

    groups = {}
    for p in np.flatnonzero(level >= 1):
        key = (int(level[p]), int(cell[p, 0]) // 2, int(cell[p, 1]) // 2)
        groups.setdefault(key, []).append(int(p))

    family = np.full((n, 4), -1, dtype=np.int32)
    for key, members in groups.items():
        if len(members) > 4:
            raise ValueError(f"parent cell {key}: {len(members)} elements of one level")
        if len(members) < 4:
            continue
        row = np.full(4, -1, dtype=np.int32)
        for p in members:
            child = int(cell[p, 0] % 2 + 2 * (cell[p, 1] % 2))
            if row[child] >= 0:
                raise ValueError(f"parent cell {key}: elements {int(row[child])} and {p} are both child {child}")
            row[child] = p
        family[members] = row
    return family
