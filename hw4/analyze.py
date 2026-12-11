from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from symbolic import equation, fit, predict, relative_rmse
from wavefunctions import psi_2s, psi_2p, psi_3d, sample_points

HERE = Path(__file__).resolve().parent


def analyze() -> None:
    """Fit the three orbitals and compare the equations to held-out values."""
    r, z = sample_points(400, seed=42)
    r_val, z_val = sample_points(200, seed=43)
    r_test, z_test = sample_points(1000, seed=44)
    orbitals = ((r"$2s$", psi_2s), (r"$2p_z$", psi_2p), (r"$3d_{z^2}$", psi_3d))

    # View one slice along +z and one from pole to pole at fixed radius.
    radius = np.linspace(0, 24, 300)
    angle = np.linspace(0, 180, 300)
    shell_r = np.full_like(angle, 4)
    shell_z = shell_r * np.cos(np.deg2rad(angle))
    figure, axes = plt.subplots(2, 3, figsize=(10, 5.5), layout="constrained")

    for column, (name, wavefunction) in enumerate(orbitals):
        model = fit(r, z, wavefunction(r, z), r_val, z_val, wavefunction(r_val, z_val))
        actual = wavefunction(r_test, z_test)
        fitted = predict(r_test, z_test, *model)
        rmse = np.sqrt(np.mean((actual - fitted)**2))
        print(name.strip("$"), equation(*model))
        print(f"  Test RMSE {rmse:.2e} | relative RMSE {relative_rmse(actual, fitted):.2e}")

        radial = wavefunction(radius, radius)
        angular = wavefunction(shell_r, shell_z)
        limit = 1.10 * max(np.max(np.abs(radial)), np.max(np.abs(angular)))
        for axis, position, exact, prediction in (
            (axes[0, column], radius, radial, predict(radius, radius, *model)),
            (axes[1, column], angle, angular, predict(shell_r, shell_z, *model)),
        ):
            axis.plot(position, exact, label="Exact", color="0.25", linewidth=2.5)
            axis.plot(position, prediction, "--", label="Fit", color="tab:orange")
            axis.axhline(0, color="0.82", linewidth=0.8, zorder=0)
            axis.set_ylim(-limit, limit)

        axes[0, column].set_title(name)
        axes[0, column].set_xlabel(r"$r/a_0$ along $+z$")
        axes[1, column].set_xlabel(r"$\theta$ (degrees) at $r=4a_0$")
        axes[1, column].set_xticks((0, 45, 90, 135, 180))

    axes[0, 0].legend()
    for axis in axes[:, 0]:
        axis.set_ylabel(r"$a_0^{3/2}\,\psi$")
    path = HERE / "figures" / "hydrogen_fits.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    analyze()
