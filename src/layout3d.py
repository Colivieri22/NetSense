"""Dove mettere ogni neurone nello spazio 3D e quali collegamenti disegnare."""
import math

import numpy as np

LAYER_GAP = 4.0  # distanza tra un pannello e il successivo, lungo x
PANEL_SIZE = 6.0  # ogni pannello occupa circa un quadrato 6 x 6


def grid_positions(n, layer_index):
    """Coordinate (x, y, z) di n neuroni sul pannello numero layer_index."""
    cols = 1 if n <= 10 else math.ceil(math.sqrt(n))  # pochi neuroni: una colonna
    rows = math.ceil(n / cols)
    spacing = PANEL_SIZE / max(cols, rows)
    positions = []
    for i in range(n):
        r, c = divmod(i, cols)
        y = (c - (cols - 1) / 2) * spacing
        z = ((rows - 1) / 2 - r) * spacing
        positions.append((layer_index * LAYER_GAP, y, z))
    return np.array(positions)


def strongest_edges(weight, k):
    """Per ogni neurone di arrivo, i k collegamenti con il peso piu' forte.

    weight ha forma (neuroni di arrivo, neuroni di partenza), come in nn.Linear.
    Restituisce coppie (partenza, arrivo).
    """
    strength = np.abs(weight)
    top = np.argsort(strength, axis=1)[:, -k:]  # i k indici piu' forti di ogni riga
    return [(int(src), dst) for dst, row in enumerate(top) for src in row]