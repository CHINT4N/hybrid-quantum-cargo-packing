"""3D placement of boxes inside a load zone (extreme-point heuristic).

Each zone keeps a list of placed boxes and candidate 'extreme points'.
A new box is tried at every point (lowest, most forward first) in all six
orientations; it must stay inside the zone, not overlap, and be supported
from below on at least SUPPORT of its base area.

Packing runs in local zone coordinates starting from the outer side wall, so
right-hand zones are mirrored when converted to boot coordinates (keeps the
layout symmetric instead of drifting to the left).
"""
from dataclasses import dataclass, field
from itertools import permutations

SUPPORT = 0.7
EPS = 1e-6


@dataclass
class Box:
    item: int
    x: float
    y: float
    z: float
    l: float
    w: float
    h: float

    @property
    def centre(self):
        return (self.x + self.l / 2, self.y + self.w / 2, self.z + self.h / 2)


def _overlap_1d(a0, a1, b0, b1):
    return max(0.0, min(a1, b1) - max(a0, b0))


@dataclass
class ZoneState:
    zone: object
    boxes: list = field(default_factory=list)
    points: list = field(default_factory=list)

    def __post_init__(self):
        self.points = [(0.0, 0.0, 0.0)]
        self.mirror = self.zone.dy > 0

    def global_boxes(self):
        zn, out = self.zone, []
        for b in self.boxes:
            y = zn.y0 + (zn.W - b.y - b.w if self.mirror else b.y)
            out.append(Box(b.item, zn.x0 + b.x, y, b.z, b.l, b.w, b.h))
        return out

    def _fits(self, x, y, z, l, w, h):
        zn = self.zone
        if x + l > zn.L + EPS or y + w > zn.W + EPS or z + h > zn.H + EPS:
            return False
        support = 0.0
        for b in self.boxes:
            ox = _overlap_1d(x, x + l, b.x, b.x + b.l)
            oy = _overlap_1d(y, y + w, b.y, b.y + b.w)
            oz = _overlap_1d(z, z + h, b.z, b.z + b.h)
            if ox > EPS and oy > EPS and oz > EPS:
                return False
            if abs(b.z + b.h - z) < EPS:
                support += ox * oy
        return z < EPS or support >= SUPPORT * l * w

    def try_add(self, idx, item):
        """Place item if possible (local coordinates); returns the Box or None."""
        dims = sorted(set(permutations((item.l, item.w, item.h))), key=lambda d: d[2])  # flat first
        for (x, y, z) in sorted(self.points, key=lambda p: (p[2], p[0], p[1])):
            for (l, w, h) in dims:
                if self._fits(x, y, z, l, w, h):
                    box = Box(idx, x, y, z, l, w, h)
                    self.boxes.append(box)
                    self.points.remove((x, y, z))
                    self.points += [(x + l, y, z), (x, y + w, z), (x, y, z + h)]
                    return box
        return None
