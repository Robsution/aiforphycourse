import numpy as np
from numpy.typing import NDArray


def sample_points(count: int, seed: int) -> tuple[NDArray, NDArray]:
    """Return r/a0 and z/a0 at random points, with 0 <= r/a0 <= 24."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0, 24, count)

    # Uniform cos(theta) samples both hemispheres evenly.
    cos_theta = rng.uniform(-1, 1, count)
    z = r * cos_theta
    return r, z


def psi_2s(r: NDArray, z: NDArray) -> NDArray:
    """Return the signed 2s amplitude in units of a0^(-3/2)."""
    return (2 - r) * np.exp(-r / 2) / (4 * np.sqrt(2 * np.pi))


def psi_2p(r: NDArray, z: NDArray) -> NDArray:
    """Return the signed 2p_z amplitude in units of a0^(-3/2)."""
    return z * np.exp(-r / 2) / (4 * np.sqrt(2 * np.pi))


def psi_3d(r: NDArray, z: NDArray) -> NDArray:
    """Return the signed 3d_z^2 amplitude in units of a0^(-3/2)."""
    return (3 * z**2 - r**2) * np.exp(-r / 3) / (81 * np.sqrt(6 * np.pi))
