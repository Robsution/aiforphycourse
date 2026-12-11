import numpy as np
from numpy.typing import NDArray

from symbolic import equation, fit, predict, relative_rmse
from wavefunctions import sample_points


def example(r: NDArray, z: NDArray) -> NDArray:
    """A made-up function with a mixed r*z term and a decay between grid points."""
    return (0.8 - 0.2 * r * z) * np.exp(-0.731 * r)


def try_fit() -> None:
    """See what the fitter picks with exact samples and with a little noise."""
    r, z = sample_points(400, seed=42)
    r_val, z_val = sample_points(200, seed=43)
    r_test, z_test = sample_points(1000, seed=44)
    train = example(r, z)
    validation = example(r_val, z_val)
    actual = example(r_test, z_test)
    rng = np.random.default_rng(45)

    print("Target:", "(0.8 - 0.2*r*z) * exp(-0.731*r)")
    for fraction in (0.0, 0.02):
        # Add noise to training and validation only. Compare to the clean curve.
        sigma = fraction * np.sqrt(np.mean(train**2))
        noisy_train = train + rng.normal(0, sigma, len(train))
        noisy_val = validation + rng.normal(0, sigma, len(validation))
        model = fit(r, z, noisy_train, r_val, z_val, noisy_val)
        fitted = predict(r_test, z_test, *model)
        print(f"\nNoise std. = {fraction:.0%} of training RMS")
        print(equation(*model))
        print(f"Relative error on clean points = {relative_rmse(actual, fitted):.2e}")


if __name__ == "__main__":
    try_fit()
