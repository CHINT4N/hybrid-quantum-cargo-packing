"""Problem data: boot geometry, load zones and luggage items.

Coordinates (cm): x = depth (0 at rear-seat back, L at tailgate),
y = width (0 left, W right), z = height (0 at boot floor).
"""
import math
from dataclasses import dataclass

import numpy as np

VOL_UNIT = 5  # litres per discrete volume unit used inside the optimisation models


@dataclass
class Item:
    name: str
    l: float
    w: float
    h: float
    weight: int  # kg
    priority: int  # 1 (optional) .. 10 (must carry)

    @property
    def volume(self):  # litres
        return self.l * self.w * self.h / 1000

    @property
    def vol_units(self):
        return math.ceil(self.volume / VOL_UNIT)


@dataclass
class Zone:
    name: str
    x0: float
    y0: float
    L: float
    W: float
    H: float
    dx: int  # integer longitudinal offset of zone centre from boot centre (grid units)
    dy: int  # integer lateral offset of zone centre from boot centre (grid units)

    @property
    def volume(self):
        return self.L * self.W * self.H / 1000


@dataclass
class Boot:
    L: float = 100.0
    W: float = 120.0
    H: float = 55.0
    payload: int = 120  # kg
    fill_factor: float = 0.85  # usable share of zone volume (packing losses)
    nx: int = 2  # zones along depth
    ny: int = 2  # zones across width

    def zones(self):
        names_x = ["front", "rear"] if self.nx == 2 else [f"x{i}" for i in range(self.nx)]
        names_y = ["left", "right"] if self.ny == 2 else [f"y{j}" for j in range(self.ny)]
        zl, zw = self.L / self.nx, self.W / self.ny
        zones = []
        for i in range(self.nx):
            for j in range(self.ny):
                name = names_y[j] if self.nx == 1 else f"{names_x[i]}-{names_y[j]}"
                zones.append(Zone(name, i * zl, j * zw, zl, zw, self.H,
                                  dx=2 * i - (self.nx - 1), dy=2 * j - (self.ny - 1)))
        return zones

    def zone_cap_units(self, zone):
        return math.floor(self.fill_factor * zone.volume / VOL_UNIT)


# name, l, w, h (cm), weight (kg), priority range
CATALOGUE = [
    ("Cabin suitcase", 55, 40, 23, 9, (6, 9)),
    ("Medium suitcase", 60, 42, 25, 15, (5, 9)),
    ("Duffel bag", 55, 30, 30, 8, (3, 7)),
    ("Backpack", 45, 30, 20, 6, (4, 8)),
    ("Grocery crate", 40, 30, 25, 11, (2, 6)),
    ("Water pack", 40, 27, 25, 18, (2, 5)),
    ("Cooler box", 50, 35, 38, 14, (3, 7)),
    ("Toolbox", 48, 25, 22, 15, (5, 10)),
    ("Laptop bag", 42, 30, 10, 4, (7, 10)),
    ("Shoe box", 35, 25, 15, 2, (1, 4)),
    ("Camera case", 45, 35, 20, 7, (5, 9)),
    ("Folded pram", 55, 40, 30, 10, (6, 10)),
]


def random_instance(n_items, seed=0):
    """Sample n items from the catalogue with small weight noise and random priority."""
    rng = np.random.default_rng(seed)
    items = []
    for k in range(n_items):
        name, l, w, h, kg, (p_lo, p_hi) = CATALOGUE[rng.integers(len(CATALOGUE))]
        weight = max(1, int(round(kg * rng.uniform(0.85, 1.15))))
        priority = int(rng.integers(p_lo, p_hi + 1))
        items.append(Item(f"{name} #{k + 1}", l, w, h, weight, priority))
    return items
