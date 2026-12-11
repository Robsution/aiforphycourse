from itertools import combinations

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import minimize_scalar

TERM_NAMES = ("1", "r", "z", "r**2", "r*z", "z**2")


def polynomial_terms(r: NDArray, z: NDArray) -> NDArray:
    """Evaluate all polynomial terms through degree two at each point."""
    return np.column_stack((np.ones_like(r), r, z, r**2, r*z, z**2))


def predict(r: NDArray, z: NDArray, terms: tuple[int, ...],
            coefficients: NDArray, decay: float) -> NDArray:
    """Evaluate the fitted polynomial times its exponential factor."""
    polynomial = polynomial_terms(r, z)[:, terms] @ coefficients
    return polynomial * np.exp(-decay * r)


def relative_rmse(actual: NDArray, predicted: NDArray) -> float:
    """Divide the RMS error by the RMS amplitude of the exact samples."""
    scale = np.linalg.norm(actual)
    if scale == 0:
        raise ValueError("Relative RMSE needs at least one nonzero target value.")
    return float(np.linalg.norm(actual - predicted) / scale)


def fit_coefficients(r: NDArray, columns: NDArray, values: NDArray,
                     decay: float) -> tuple[NDArray, float]:
    """At a fixed decay rate, solve for the coefficients and training MSE."""
    design = columns * np.exp(-decay * r)[:, None]
    coefficients = np.linalg.lstsq(design, values, rcond=None)[0]
    mse = np.mean((values - design @ coefficients)**2)
    return coefficients, float(mse)


def fit(r: NDArray, z: NDArray, values: NDArray,
        r_val: NDArray, z_val: NDArray, values_val: NDArray
        ) -> tuple[tuple[int, ...], NDArray, float]:
    """Find a short expression that predicts the validation amplitudes.

    Args:
        r, z, values: Training coordinates and signed amplitudes.
        r_val, z_val, values_val: Separate points for comparing expressions.

    Returns:
        The selected term indices, fitted coefficients, and fitted decay rate.
    """
    library = polynomial_terms(r, z)
    rates = np.linspace(0.05, 1.25, 49)
    candidates = []

    # Check every distinct subset with one, two or three terms.
    for size in (1, 2, 3):
        for terms in combinations(range(len(TERM_NAMES)), size):
            columns = library[:, terms]

            # Scan broadly, then refine around the best grid point.
            def loss(decay: float) -> float:
                return fit_coefficients(r, columns, values, decay)[1]

            grid_losses = [loss(rate) for rate in rates]
            best = int(np.argmin(grid_losses))
            decay = rates[best]
            bracket = (rates[max(best - 1, 0)], rates[min(best + 1, len(rates) - 1)])
            result = minimize_scalar(loss, bounds=bracket, method="bounded",
                                     options={"xatol": 1e-12})
            if result.fun < grid_losses[best]:
                decay = result.x

            coefficients, _ = fit_coefficients(r, columns, values, decay)
            fitted = predict(r_val, z_val, terms, coefficients, decay)
            error = relative_rmse(values_val, fitted)
            candidates.append((error, terms, coefficients, float(decay)))

    # Start with the most accurate fit, then look for a shorter one close to it.
    best_error = min(error for error, *_ in candidates)
    best_rank = (len(TERM_NAMES) + 1, float("inf"))
    for error, terms, coefficients, decay in candidates:
        rank = (len(terms), error)
        if error <= best_error + 1e-6 and rank < best_rank:
            best_rank = rank
            best_fit = terms, coefficients, decay
    return best_fit


def equation(terms: tuple[int, ...], coefficients: NDArray, decay: float) -> str:
    """Write the learned expression using its term names and fitted numbers."""
    pieces = []
    for index, coefficient in zip(terms, coefficients):
        term = f"{abs(coefficient):.9g}"
        if index != 0:
            term += f"*{TERM_NAMES[index]}"
        if pieces:
            term = (" - " if coefficient < 0 else " + ") + term
        elif coefficient < 0:
            term = "-" + term
        pieces.append(term)
    return f"({''.join(pieces)}) * exp(-{decay:.9g}*r)"
