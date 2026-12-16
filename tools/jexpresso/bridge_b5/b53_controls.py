"""Bridge B5.3, the control: the hand values of the two indicators, by a second arithmetic.

Run before the item's probe is written. It starts no Julia and calls nothing
of the glue. Every instance of the probe is described here by its geometry
and by its data as polynomials, each value is worked on paper in the B5
explanation file (B5.3, beat 1, section 3), and this file computes each one
again by an arithmetic that shares no step with the glue's:

  modal      The glue goes from nodal values to Legendre coefficients and sums
             the coefficients with max(k, l) = N. Here the element's
             polynomial is projected onto degree N - 1 in each direction by
             Gauss quadrature, and the remainder's square is integrated by
             Gauss quadrature. No LGL node is used.
  face_jump  The glue reads traces from nodal arrays by a slice number, pairs
             them from face lists, and on a 2:1 face multiplies the parent's
             trace by the mortar's interpolation. Here two elements are
             neighbors when their rectangles share a piece of a side. On that
             piece each element's polynomial is evaluated at the physical
             points of the LGL nodes, and the absolute difference is summed
             with the LGL weights. No slice, no half, no reversal flag and no
             interpolation matrix is used.

The face jump is defined by LGL quadrature, so its paper value is the
quadrature's sum. The exact integral of an absolute value differs: the mean of
|eta| over a side is 1/2, and the five-point value is 1/10 + 7 sqrt(21) / 90.

An element is a rectangle with a lower-left corner and two extents, and a
function f(xi, eta) of its own reference coordinates on [-1, 1]. ``flip_y``
says that its eta runs against the physical y, which is what a reversed
conforming face means to the glue: the second element's trace, ascending in
its own coordinate, runs against the first's.

The instances. N = ngl - 1.

  modal2   ngl 2. E1, 2 by 1, corner values 0, 1, 0, 3. E2, 1 by 1, corner
           values 2, 2, 5, 7. Corners in the order (-,-), (+,-), (-,+), (+,+).
  conf2    The same two elements side by side: E1's x-max on E2's x-min.
  rev2     conf2 with E2's eta turned over.
  up2      ngl 2. A parent, 2 by 2, with f = 1 + eta. One child, 1 by 1, on
           the upper half of its x-max side, with f = 0.
  lo2      The same with the child on the lower half.
  both2    The parent with both children. The two children are neighbors
           of each other too: the upper one's y-min is on the lower one's
           y-max, and both are 0 there.
  modal5   ngl 5. E1, 2 by 1, f = P_4(xi). E2, 1 by 1,
           f = 5 + xi + 3 P_4(eta) + 2 P_4(xi) P_4(eta).
  abs5     ngl 5. E1, 2 by 1, f = eta, beside E2, 1 by 1, f = 0.
  cont5    The same with f = eta on both: continuous across the face.
  rev5     cont5 with E2's eta turned over.
  yface5   ngl 5. E1, 3 by 1, f = xi, below E2, 3 by 2, f = 0.
  up5, lo5, both5   up2, lo2 and both2 at ngl 5.
  alone    ngl 5. One element with no neighbor.

Expectations, written before the first run: every paper value below equals
this file's value to 1e-13, and the three that are 0 on paper are 0 exactly.

  modal2   2 sqrt(2) / 3 on E1 and sqrt(13) / 3 on E2
  conf2    3/2 on both
  rev2     5/2 on both
  up2      3/2 on the parent and on the child
  lo2      1/2 on the parent and on the child
  both2    1 on the parent, 3/4 on the upper child, 1/4 on the lower: each
           child's own side adds a length of 1 with no jump
  modal5   sqrt(2) / 3 on E1 and sqrt(85) / 9 on E2
  abs5     1/10 + 7 sqrt(21) / 90 on both
  cont5    0 on both
  rev5     1/5 + 7 sqrt(21) / 45 on both
  yface5   1/10 + 7 sqrt(21) / 90 on both
  up5, lo5, both5   as up2, lo2 and both2
  alone    0

Lines, tab-separated:

    record   name, value
    hand     instance, indicator, element, the paper value, this file's
             value, their absolute difference, ``met`` or ``missed``
    result   ``control``, OK or FAIL, the number of values missed

It needs numpy and nothing else, and no variable of the bridge's.

    python b53_controls.py
"""

import math
import sys

import numpy as np
from numpy.polynomial import legendre

# The bound on a paper value that is not 0. A paper value of 0 is met exactly.
BOUND = 1e-13
# Gauss points a side: exact for the products of degree up to 16 that appear here.
GAUSS = 12

ROOT = math.sqrt(3.0 / 7.0)
# The LGL nodes and weights, typed here and read from nowhere.
LGL = {
    2: ((-1.0, 1.0), (1.0, 1.0)),
    5: ((-1.0, -ROOT, 0.0, ROOT, 1.0), (0.1, 49.0 / 90.0, 32.0 / 45.0, 49.0 / 90.0, 0.1)),
}


def p4(x):
    """The Legendre polynomial of degree 4, written out."""
    return (35.0 * x**4 - 30.0 * x**2 + 3.0) / 8.0


class Element:
    """A rectangle and a polynomial of its own reference coordinates."""

    def __init__(self, x0, y0, hx, hy, f, flip_y=False):
        self.x0, self.y0, self.hx, self.hy, self.f, self.flip_y = x0, y0, hx, hy, f, flip_y

    def at(self, x, y):
        """The element's value at a physical point of its closure."""
        xi = 2.0 * (x - self.x0) / self.hx - 1.0
        eta = 2.0 * (y - self.y0) / self.hy - 1.0
        return self.f(xi, -eta if self.flip_y else eta)


def bilinear(c00, c10, c01, c11):
    """The bilinear function with the corner values at (-,-), (+,-), (-,+), (+,+)."""
    a = (c00 + c10 + c01 + c11) / 4.0
    b = (-c00 + c10 - c01 + c11) / 4.0
    c = (-c00 - c10 + c01 + c11) / 4.0
    d = (c00 - c10 - c01 + c11) / 4.0
    return lambda xi, eta: a + b * xi + c * eta + d * xi * eta


def modal(element, ngl):
    """The L2 norm over the element of f less its projection onto degree N - 1 in each direction."""
    n = ngl - 1
    points, weights = legendre.leggauss(GAUSS)
    values = np.array([[element.f(x, y) for y in points] for x in points])
    basis = np.array([legendre.legval(points, [0.0] * k + [1.0]) for k in range(n)])
    scale = np.array([(2.0 * k + 1.0) / 2.0 for k in range(n)])
    coefficients = np.einsum("kx,ly,xy,x,y->kl", basis, basis, values, weights, weights)
    coefficients = coefficients * scale[:, None] * scale[None, :]
    projected = np.einsum("kl,kx,ly->xy", coefficients, basis, basis)
    square = float(np.einsum("xy,x,y->", (values - projected) ** 2, weights, weights))
    return math.sqrt(element.hx * element.hy / 4.0 * square)


def shared_pieces(elements):
    """Every piece of a side that two elements share: (first, second, axis, fixed, lo, hi).

    ``axis`` is the axis the piece runs along, ``fixed`` the other coordinate
    on it, and ``lo`` to ``hi`` its extent.
    """
    pieces = []
    for i, a in enumerate(elements):
        for j, b in enumerate(elements):
            if i == j:
                continue
            if a.x0 + a.hx == b.x0:
                lo, hi = max(a.y0, b.y0), min(a.y0 + a.hy, b.y0 + b.hy)
                if hi > lo:
                    pieces.append((i, j, 1, b.x0, lo, hi))
            if a.y0 + a.hy == b.y0:
                lo, hi = max(a.x0, b.x0), min(a.x0 + a.hx, b.x0 + b.hx)
                if hi > lo:
                    pieces.append((i, j, 0, b.y0, lo, hi))
    return pieces


def face_jump(elements, ngl):
    """Each element's mean absolute jump over the part of its boundary that has a neighbor."""
    nodes, weights = LGL[ngl]
    num = [0.0] * len(elements)
    length = [0.0] * len(elements)
    for i, j, axis, fixed, lo, hi in shared_pieces(elements):
        total = 0.0
        for node, weight in zip(nodes, weights, strict=True):
            along = lo + (node + 1.0) / 2.0 * (hi - lo)
            point = (along, fixed) if axis == 0 else (fixed, along)
            total += weight * abs(elements[i].at(*point) - elements[j].at(*point))
        part = (hi - lo) / 2.0 * total
        for e in (i, j):
            num[e] += part
            length[e] += hi - lo
    return [num[e] / length[e] if length[e] > 0 else 0.0 for e in range(len(elements))]


def instances():
    """Every instance: its name, ngl, its elements with their names, and the indicator read on it."""

    def zero(xi, eta):
        return 0.0

    def eta_only(xi, eta):
        return eta

    def parent_f(xi, eta):
        return 1.0 + eta

    e1 = bilinear(0.0, 1.0, 0.0, 3.0)
    e2 = bilinear(2.0, 2.0, 5.0, 7.0)
    out = [
        ("modal2", 2, "modal", [("E1", Element(0, 0, 2, 1, e1)), ("E2", Element(2, 0, 1, 1, e2))]),
        ("conf2", 2, "face_jump", [("E1", Element(0, 0, 2, 1, e1)), ("E2", Element(2, 0, 1, 1, e2))]),
        ("rev2", 2, "face_jump", [("E1", Element(0, 0, 2, 1, e1)), ("E2", Element(2, 0, 1, 1, e2, flip_y=True))]),
        (
            "modal5",
            5,
            "modal",
            [
                ("E1", Element(0, 0, 2, 1, lambda xi, eta: p4(xi))),
                ("E2", Element(2, 0, 1, 1, lambda xi, eta: 5.0 + xi + 3.0 * p4(eta) + 2.0 * p4(xi) * p4(eta))),
            ],
        ),
        ("abs5", 5, "face_jump", [("E1", Element(0, 0, 2, 1, eta_only)), ("E2", Element(2, 0, 1, 1, zero))]),
        ("cont5", 5, "face_jump", [("E1", Element(0, 0, 2, 1, eta_only)), ("E2", Element(2, 0, 1, 1, eta_only))]),
        (
            "rev5",
            5,
            "face_jump",
            [("E1", Element(0, 0, 2, 1, eta_only)), ("E2", Element(2, 0, 1, 1, eta_only, flip_y=True))],
        ),
        (
            "yface5",
            5,
            "face_jump",
            [("E1", Element(0, 0, 3, 1, lambda xi, eta: xi)), ("E2", Element(0, 1, 3, 2, zero))],
        ),
        ("alone", 5, "face_jump", [("E1", Element(0, 0, 2, 1, eta_only))]),
    ]
    for ngl in (2, 5):
        parent = ("parent", Element(0, 0, 2, 2, parent_f))
        upper = ("upper", Element(2, 1, 1, 1, zero))
        lower = ("lower", Element(2, 0, 1, 1, zero))
        out.append((f"up{ngl}", ngl, "face_jump", [parent, upper]))
        out.append((f"lo{ngl}", ngl, "face_jump", [parent, lower]))
        out.append((f"both{ngl}", ngl, "face_jump", [parent, upper, lower]))
    return out


def paper():
    """The values worked on paper, by (instance, element)."""
    five = 1.0 / 10.0 + 7.0 * math.sqrt(21.0) / 90.0
    out = {
        ("modal2", "E1"): 2.0 * math.sqrt(2.0) / 3.0,
        ("modal2", "E2"): math.sqrt(13.0) / 3.0,
        ("conf2", "E1"): 1.5,
        ("conf2", "E2"): 1.5,
        ("rev2", "E1"): 2.5,
        ("rev2", "E2"): 2.5,
        ("modal5", "E1"): math.sqrt(2.0) / 3.0,
        ("modal5", "E2"): math.sqrt(85.0) / 9.0,
        ("abs5", "E1"): five,
        ("abs5", "E2"): five,
        ("cont5", "E1"): 0.0,
        ("cont5", "E2"): 0.0,
        ("rev5", "E1"): 2.0 * five,
        ("rev5", "E2"): 2.0 * five,
        ("yface5", "E1"): five,
        ("yface5", "E2"): five,
        ("alone", "E1"): 0.0,
    }
    for ngl in (2, 5):
        out[(f"up{ngl}", "parent")] = 1.5
        out[(f"up{ngl}", "upper")] = 1.5
        out[(f"lo{ngl}", "parent")] = 0.5
        out[(f"lo{ngl}", "lower")] = 0.5
        out[(f"both{ngl}", "parent")] = 1.0
        out[(f"both{ngl}", "upper")] = 0.75
        out[(f"both{ngl}", "lower")] = 0.25
    return out


def line(*parts):
    print("\t".join(str(p) for p in parts), flush=True)


def main():
    line("record", "python", sys.version.split()[0])
    line("record", "numpy", np.__version__)
    line("record", "bound", BOUND)
    line("record", "gauss_points", GAUSS)
    wanted = paper()
    seen = set()
    missed = 0
    for name, ngl, indicator, named in instances():
        elements = [element for _, element in named]
        if indicator == "modal":
            got = [modal(element, ngl) for element in elements]
        else:
            got = face_jump(elements, ngl)
        for (label, _), value in zip(named, got, strict=True):
            want = wanted[(name, label)]
            seen.add((name, label))
            difference = abs(value - want)
            ok = value == 0.0 if want == 0.0 else difference <= BOUND
            missed += 0 if ok else 1
            line("hand", name, indicator, label, repr(want), repr(value), repr(difference), "met" if ok else "missed")
    unread = sorted(set(wanted) - seen)
    line("record", "paper_values", len(wanted), "read", len(seen), "unread", unread)
    missed += len(unread)
    line("result", "control", "OK" if missed == 0 else "FAIL", missed)
    line("sequence_done")
    return 0 if missed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
