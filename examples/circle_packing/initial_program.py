"""Small valid seed program for the Circle Packing Environment example."""

import numpy as np


def run_packing():
    """Place 25 grid circles and one zero-radius circle."""

    axis = np.linspace(0.1, 0.9, 5)
    centers = np.array([(x, y) for y in axis for x in axis] + [(0.0, 0.0)])
    radii = np.array([0.1] * 25 + [0.0])
    return centers, radii, float(np.sum(radii))
