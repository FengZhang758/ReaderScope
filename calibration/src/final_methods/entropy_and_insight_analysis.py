from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

# Matplotlib and fontconfig otherwise try to write below the user's home
# directory.  Set writable defaults before matplotlib is imported lazily by
# the reporting functions near the end of this file.
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")

import numba
import numpy as np
from numba.core.typing import cffi_utils
from numpy import (
    arccos,
    ascontiguousarray,
    diff,
    double,
    eye,
    interp,
    isfinite,
    linspace,
    ones,
    roll,
    sqrt,
    zeros,
)
from numpy.linalg import det, norm, solve, svd

try:
    # NumPy >= 2.0
    from numpy import trapezoid
except ImportError:
    # NumPy < 2.0
    from numpy import trapz as trapezoid

try:
    import _DP
except ImportError as exc:
    raise ImportError(
        "The compiled '_DP' module is required. Install/build fdasrsf before importing this module."
    ) from exc


ffi = _DP.ffi
lib = _DP.lib
DP = lib.DP
cffi_utils.register_module(_DP)

_NORM_EPS = 1e-12
_MONOTONICITY_TOL = 1e-10
_MAX_PROJECTION_ITERATIONS = 300


@numba.njit()
def grad(f, binsize):
    """Finite-difference derivative on a uniformly spaced one-dimensional grid."""
    n = f.shape[0]
    if n < 2:
        raise ValueError("grad requires at least two samples")
    if binsize <= 0.0:
        raise ValueError("binsize must be positive")

    g = zeros(n)
    g[0] = (f[1] - f[0]) / binsize
    g[-1] = (f[-1] - f[-2]) / binsize

    if n > 2:
        g[1:-1] = (f[2:] - f[:-2]) / (2.0 * binsize)

    return g


@numba.njit()
def _normalize_gamma(gam):
    """Normalize a warping function to [0, 1] and validate monotonicity."""
    M = gam.shape[0]
    if M < 2:
        raise ValueError("A warping function requires at least two samples")

    span = gam[-1] - gam[0]
    if not isfinite(span) or span <= _NORM_EPS:
        raise ValueError("Degenerate warping function returned by DP")

    out = (gam - gam[0]) / span
    for i in range(M):
        if not isfinite(out[i]):
            raise ValueError("Warping function contains a non-finite value")
        if i > 0 and out[i] < out[i - 1]:
            if out[i - 1] - out[i] > _MONOTONICITY_TOL:
                raise ValueError("Warping function is not monotone")
            out[i] = out[i - 1]

    # Set the endpoints exactly to reduce finite-difference round-off.
    out[0] = 0.0
    out[-1] = 1.0
    return out


@numba.njit()
def _nonnegative_derivative(gam, binsize):
    """Differentiate gamma and clip only tiny negative round-off errors."""
    gam_dev = grad(gam, binsize)
    for i in range(gam_dev.shape[0]):
        if not isfinite(gam_dev[i]):
            raise ValueError("Warping derivative contains a non-finite value")
        if gam_dev[i] < -_MONOTONICITY_TOL:
            raise ValueError("Warping derivative is negative")
        gam_dev[i] = max(gam_dev[i], 0.0)
    return gam_dev


@numba.njit()
def warp(q1, q2):
    """Compute the optimal warping between two one-dimensional SRVFs."""
    if q1.shape[0] != q2.shape[0]:
        raise ValueError("q1 and q2 must have the same length")
    if q1.shape[0] < 2:
        raise ValueError("q1 and q2 require at least two samples")

    q1 = ascontiguousarray(q1.astype(double))
    q2 = ascontiguousarray(q2.astype(double))

    q1_norm = norm(q1)
    q2_norm = norm(q2)
    if q1_norm <= _NORM_EPS or q2_norm <= _NORM_EPS:
        raise ValueError("Cannot warp an all-zero SRVF")

    q1 = ascontiguousarray(q1 / q1_norm)
    q2 = ascontiguousarray(q2 / q2_norm)

    M = q1.shape[0]
    n1 = 1
    lam = 0.0
    disp = 0
    gam = ascontiguousarray(zeros(M))

    q2_ptr = ffi.from_buffer(q2)
    q1_ptr = ffi.from_buffer(q1)
    gam_ptr = ffi.from_buffer(gam)
    DP(q2_ptr, q1_ptr, n1, M, lam, disp, gam_ptr)

    return gam


@numba.njit()
def basis(q):
    """Construct the gradient basis used by the closed-curve projection."""
    n, T = q.shape
    qnorm = zeros(T)
    for t in range(T):
        qnorm[t] = norm(q[:, t])

    delG = []
    for i in range(n):
        delGi = zeros((n, T))
        for t in range(T):
            if qnorm[t] > _NORM_EPS:
                coefficient = q[i, t] / qnorm[t]
            else:
                coefficient = 0.0

            for j in range(n):
                delGi[j, t] = coefficient * q[j, t]
                if j == i:
                    delGi[j, t] += qnorm[t]

        delG.append(delGi)

    return delG


@numba.njit()
def freshape(f):
    """Flatten an n x M curve in sample-major (interleaved) order for DP."""
    n, M = f.shape
    out = zeros(M * n)
    for t in range(M):
        for i in range(n):
            out[t * n + i] = f[i, t]
    return out


@numba.njit()
def warp_curve(q1, q2):
    """Compute the optimal warping between two R^n-valued SRVFs."""
    if q1.shape[0] != q2.shape[0] or q1.shape[1] != q2.shape[1]:
        raise ValueError("q1 and q2 must have the same shape")

    n1, M = q1.shape
    if M < 2:
        raise ValueError("q1 and q2 require at least two samples")

    q1i = ascontiguousarray(freshape(q1))
    q2i = ascontiguousarray(freshape(q2))
    gam = ascontiguousarray(zeros(M))

    lam = 0.0
    disp = 0
    q1_ptr = ffi.from_buffer(q1i)
    q2_ptr = ffi.from_buffer(q2i)
    gam_ptr = ffi.from_buffer(gam)
    DP(q2_ptr, q1_ptr, n1, M, lam, disp, gam_ptr)

    return gam


@numba.njit()
def shift_curve(f, tau):
    """Circularly shift a closed curve whose final sample repeats its first."""
    n, T = f.shape
    if T < 2:
        raise ValueError("A closed curve requires at least two samples")

    fn = zeros((n, T))
    for i in range(n):
        fn[i, : T - 1] = roll(f[i, : T - 1], tau)
        fn[i, T - 1] = fn[i, 0]
    return fn


@numba.njit()
def c_to_q(beta, closed):
    """Convert an R^n-valued curve to its normalized SRVF representation."""
    if closed != 0 and closed != 1:
        raise ValueError("closed must be 0 or 1")

    n, T = beta.shape
    if T < 2:
        raise ValueError("A curve requires at least two samples")

    v = zeros((n, T))
    for i in range(n):
        v[i, :] = grad(beta[i, :], 1.0 / (T - 1))

    q = zeros((n, T))
    for t in range(T):
        speed = norm(v[:, t])
        if speed > _NORM_EPS:
            q[:, t] = v[:, t] / sqrt(speed)

    energy = inner_prod(q, q)
    if not isfinite(energy) or energy <= _NORM_EPS:
        raise ValueError("Cannot construct an SRVF from a constant curve")
    q = q / sqrt(energy)

    if closed == 1:
        q = proj_c(q)

    return q


@numba.njit()
def find_rot(q1, q2):
    """Find the proper orthogonal Procrustes rotation aligning q2 to q1."""
    if q1.shape[0] != q2.shape[0] or q1.shape[1] != q2.shape[1]:
        raise ValueError("q1 and q2 must have the same shape")

    q1 = ascontiguousarray(q1)
    q2 = ascontiguousarray(q2)
    n = q1.shape[0]

    A = q1.dot(q2.T)
    U, _, Vh = svd(A)
    S = eye(n)

    # Use det(U @ Vh), which remains meaningful when A is rank deficient.
    if det(U.dot(Vh)) < 0.0:
        S[-1, -1] = -1.0

    return U.dot(S).dot(Vh)


@numba.njit()
def inner_prod(q1, q2):
    """Discrete L2 inner product for equally spaced curve samples."""
    if q1.shape[0] != q2.shape[0] or q1.shape[1] != q2.shape[1]:
        raise ValueError("q1 and q2 must have the same shape")
    T = q1.shape[1]
    return (q1 * q2).sum() / T


@numba.njit()
def proj_c(q):
    """Project a normalized SRVF onto the closed-curve constraint manifold."""
    n, T = q.shape
    if n == 2:
        dt = 0.35
    elif n == 3:
        dt = 0.2
    else:
        raise ValueError("Closed-curve projection supports only n=2 or n=3")

    epsilon = 1e-6
    energy = inner_prod(q, q)
    if not isfinite(energy) or energy <= _NORM_EPS:
        raise ValueError("Cannot project an all-zero SRVF")

    qnew = q / sqrt(energy)
    s = linspace(0.0, 1.0, T)
    res = ones(n)
    J = zeros((n, n))
    qnorm = zeros(T)
    G = zeros(n)

    iteration = 0
    while norm(res) > epsilon and iteration < _MAX_PROJECTION_ITERATIONS:
        for i in range(n):
            for j in range(n):
                J[i, j] = 3.0 * trapezoid(qnew[i, :] * qnew[j, :], s)
        J += eye(n)

        for t in range(T):
            qnorm[t] = norm(qnew[:, t])

        for i in range(n):
            G[i] = trapezoid(qnew[i, :] * qnorm, s)

        res = -G
        if norm(res) <= epsilon:
            break

        x = solve(J, res)
        delG = basis(qnew)
        temp = zeros((n, T))
        for i in range(n):
            temp += x[i] * delG[i] * dt

        qnew += temp
        iteration += 1

    energy = inner_prod(qnew, qnew)
    if not isfinite(energy) or energy <= _NORM_EPS:
        raise ValueError("Closed-curve projection produced an invalid SRVF")
    qnew = qnew / sqrt(energy)

    # The upstream implementation returned q here, discarding the projection.
    return qnew


@numba.njit()
def find_seed_rot(beta1, beta2, closed):
    """Optimize rotation, seed shift, and warping for two curves."""
    if beta1.shape[0] != beta2.shape[0] or beta1.shape[1] != beta2.shape[1]:
        raise ValueError("beta1 and beta2 must have the same shape")
    if closed != 0 and closed != 1:
        raise ValueError("closed must be 0 or 1")

    beta1 = ascontiguousarray(beta1)
    beta2 = ascontiguousarray(beta2)
    q1 = c_to_q(beta1, closed)

    n, T = beta1.shape
    x = linspace(0.0, 1.0, T)

    if closed == 1:
        # Test seeds every four unique samples.  The final sample duplicates
        # the first and therefore must not be used as an additional seed.
        number_of_seeds = ((T - 2) // 4) + 1
    else:
        number_of_seeds = 1

    minE = 1e300
    q2best = q1.copy()
    found = False

    for ctr in range(number_of_seeds):
        if closed == 1:
            beta2n = shift_curve(beta2, 4 * ctr)
        else:
            beta2n = beta2

        R = find_rot(beta1, beta2n)
        beta2new = R.dot(beta2n)
        q2new = c_to_q(beta2new, closed)

        gam = _normalize_gamma(warp_curve(q2new, q1))
        gam_inverse = interp(x, gam, x)

        beta_warp = zeros((n, T))
        for j in range(n):
            beta_warp[j, :] = interp(gam_inverse, x, beta2new[j, :])

        q2new = c_to_q(beta_warp, closed)

        similarity = inner_prod(q1, q2new)
        if similarity > 1.0:
            similarity = 1.0
        elif similarity < -1.0:
            similarity = -1.0

        Ec = arccos(similarity)
        if isfinite(Ec) and Ec < minE:
            minE = Ec
            q2best = q2new.copy()
            found = True

    if not found:
        raise ValueError("No valid curve alignment was found")

    return q2best


@numba.njit()
def curve_center(beta):
    """Compute the arc-length-weighted centroid of an R^n-valued curve."""
    n, T = beta.shape
    if T < 2:
        raise ValueError("A curve requires at least two samples")

    betadot = zeros((n, T))
    for i in range(n):
        betadot[i, :] = grad(beta[i, :], 1.0 / (T - 1))

    normbetadot = zeros(T)
    integrand = zeros((n, T))
    for t in range(T):
        normbetadot[t] = norm(betadot[:, t])
        integrand[:, t] = beta[:, t] * normbetadot[t]

    s = linspace(0.0, 1.0, T)
    scale = trapezoid(normbetadot, s)
    if not isfinite(scale) or scale <= _NORM_EPS:
        raise ValueError("Cannot center a constant or zero-length curve")

    centroid = zeros(n)
    for i in range(n):
        centroid[i] = trapezoid(integrand[i, :], s) / scale

    return centroid


@numba.njit()
def efda_distance(q1, q2, alpha=0.0):
    """Calculate elastic distance between two one-dimensional SRVFs.

    Parameters
    ----------
    q1, q2 : one-dimensional arrays of equal length
        SRVF samples. q2 is aligned to q1.
    alpha : float, default=0.0
        Weight in [0, 1] between amplitude and phase distance.  Zero returns
        amplitude distance only; one returns phase distance only.
    """
    if q1.shape[0] != q2.shape[0]:
        raise ValueError("q1 and q2 must have the same length")
    if q1.shape[0] < 2:
        raise ValueError("q1 and q2 require at least two samples")
    if alpha < 0.0 or alpha > 1.0:
        raise ValueError("alpha must lie in [0, 1]")

    # Do not use (q1 - q2).sum() == 0: positive and negative differences can
    # cancel even when the arrays are different.
    if (q1 == q2).all():
        return 0.0

    q1 = ascontiguousarray(q1.astype(double))
    q2 = ascontiguousarray(q2.astype(double))
    gam = _normalize_gamma(warp(q1, q2))

    M = q1.shape[0]
    time = linspace(0.0, 1.0, M)
    binsize = 1.0 / (M - 1)
    gam_dev = _nonnegative_derivative(gam, binsize)

    warped_q2 = interp(gam, time, q2) * sqrt(gam_dev)
    squared_difference = (warped_q2 - q1) ** 2
    trapezoids = diff(time) * (squared_difference[:-1] + squared_difference[1:]) / 2.0
    amplitude_distance = sqrt(trapezoids.sum())

    psi = sqrt(gam_dev)
    phase_inner_product = trapezoid(psi, time)
    if phase_inner_product > 1.0:
        phase_inner_product = 1.0
    elif phase_inner_product < -1.0:
        phase_inner_product = -1.0
    phase_distance = arccos(phase_inner_product)

    return (1.0 - alpha) * amplitude_distance + alpha * phase_distance


@numba.njit()
def efda_distance_curve(beta1, beta2, closed, n=2):
    """Calculate elastic shape distance between two flattened R^n curves.

    Parameters
    ----------
    beta1, beta2 : one-dimensional arrays of length n*T
        Each flattened array must use coordinate-major order, for example
        ``[x_1, ..., x_T, y_1, ..., y_T]`` when n=2.
    closed : int
        Zero for open curves and one for closed curves.
    n : int, default=2
        Ambient dimension. Closed-curve projection currently supports n=2
        and n=3; open curves can use any positive n.
    """
    if beta1.shape[0] != beta2.shape[0]:
        raise ValueError("beta1 and beta2 must have the same length")
    if n < 1:
        raise ValueError("n must be positive")
    if closed != 0 and closed != 1:
        raise ValueError("closed must be 0 or 1")
    if beta1.shape[0] % n != 0:
        raise ValueError("The flattened curve length must be divisible by n")

    T = beta1.shape[0] // n
    if T < 2:
        raise ValueError("Each curve requires at least two samples")

    if (beta1 == beta2).all():
        return 0.0

    beta1 = ascontiguousarray(beta1.astype(double))
    beta2 = ascontiguousarray(beta2.astype(double))
    beta1_i = beta1.reshape((n, T))
    beta2_i = beta2.reshape((n, T))

    centroid1 = curve_center(beta1_i)
    centroid2 = curve_center(beta2_i)
    for i in range(n):
        beta1_i[i, :] -= centroid1[i]
        beta2_i[i, :] -= centroid2[i]

    q1 = ascontiguousarray(c_to_q(beta1_i, closed))
    q2 = find_seed_rot(beta1_i, beta2_i, closed)

    similarity = inner_prod(q1, q2)
    if similarity > 1.0:
        similarity = 1.0
    elif similarity < -1.0:
        similarity = -1.0

    return arccos(similarity)


# ---------------------------------------------------------------------------
# Entropy / insight calibration pipeline
# ---------------------------------------------------------------------------

LOGGER = logging.getLogger(__name__)

DIMENSIONS: tuple[Literal["entropy", "insight"], ...] = ("entropy", "insight")
TARGET_POINTS = 60
RAW_SMOOTH_WINDOW = 7
RAW_SMOOTH_POLYORDER = 3
SLOPE_SMOOTH_WINDOW = 9
SLOPE_SMOOTH_POLYORDER = 3
AMPLITUDE_QUANTILES = (0.001, 0.999)
SLOPE_QUANTILES = (0.01, 0.99)
COMBINED_FIGURE_NAME = "entropy_insight_curves_2x3.pdf"

CALIBRATION_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_PATH = CALIBRATION_ROOT / "data" / "processed_data" / "all_raw_scores.json"
DEFAULT_OUTPUT_DIR = CALIBRATION_ROOT / "results" / "final_data"


def load_raw_scores(path: str | Path = DEFAULT_INPUT_PATH) -> dict[str, Any]:
    """Load the per-story/per-reader raw score curves from JSON."""
    input_path = Path(path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Raw score file does not exist: {input_path}")

    with input_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or not data:
        raise ValueError(
            f"Expected a non-empty JSON object in {input_path}, got {type(data).__name__}."
        )
    return data


def resample_curve(values: Sequence[float], target_points: int = TARGET_POINTS) -> np.ndarray:
    """Linearly stretch or compress one curve onto a fixed [0, 1] grid."""
    if target_points < 3:
        raise ValueError("target_points must be at least 3")

    curve = np.asarray(values, dtype=float)
    if curve.ndim != 1:
        raise ValueError(f"A curve must be one-dimensional, got shape {curve.shape}.")
    if curve.size < 2:
        raise ValueError("A curve must contain at least two values.")
    if not np.isfinite(curve).all():
        raise ValueError("A curve contains NaN or infinite values.")

    old_grid = np.linspace(0.0, 1.0, curve.size)
    new_grid = np.linspace(0.0, 1.0, target_points)
    return np.interp(new_grid, old_grid, curve)


def collect_dim_curves(
    raw_scores: Mapping[str, Any],
    dim: Literal["entropy", "insight"],
) -> list[np.ndarray]:
    """Collect all valid raw curves for one requested dimension."""
    if dim not in DIMENSIONS:
        raise ValueError(f"Unsupported dimension {dim!r}; expected one of {DIMENSIONS}.")

    curve_key = f"{dim}_cur"
    curves: list[np.ndarray] = []
    skipped: list[str] = []

    for sample_name, sample in raw_scores.items():
        if not isinstance(sample, Mapping) or curve_key not in sample:
            skipped.append(str(sample_name))
            continue
        raw_curve = sample[curve_key]
        if raw_curve is None:
            skipped.append(str(sample_name))
            continue
        try:
            curve = np.asarray(raw_curve, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid {curve_key} values for sample {sample_name!r}.") from exc
        if curve.ndim == 1 and curve.size == 0:
            skipped.append(str(sample_name))
            continue
        if curve.ndim != 1 or curve.size < 2 or not np.isfinite(curve).all():
            raise ValueError(
                f"Invalid {curve_key} curve for sample {sample_name!r}: "
                f"shape={curve.shape}, finite={bool(np.isfinite(curve).all())}."
            )
        curves.append(curve)

    if skipped:
        LOGGER.warning(
            "Skipped %d samples without a usable %s (first five: %s)",
            len(skipped),
            curve_key,
            ", ".join(skipped[:5]),
        )
    if not curves:
        raise ValueError(f"No usable {curve_key} curves were found.")
    return curves


def _savgol_smooth(
    values: Sequence[float],
    window: int = RAW_SMOOTH_WINDOW,
    polyorder: int = RAW_SMOOTH_POLYORDER,
) -> np.ndarray:
    """Apply Savitzky-Golay smoothing with safe settings for short arrays."""
    from scipy.signal import savgol_filter

    curve = np.asarray(values, dtype=float)
    if curve.ndim != 1:
        raise ValueError(f"Savitzky-Golay input must be 1D, got {curve.shape}.")
    if curve.size < 3:
        return curve.copy()

    usable_window = min(int(window), curve.size if curve.size % 2 else curve.size - 1)
    usable_window = max(3, usable_window)
    if usable_window % 2 == 0:
        usable_window -= 1
    usable_polyorder = min(int(polyorder), usable_window - 1)
    return np.asarray(
        savgol_filter(
            curve,
            window_length=usable_window,
            polyorder=usable_polyorder,
        ),
        dtype=float,
    )


def _ensure_fdasrsf_numpy_compatibility() -> None:
    """Provide NumPy's newer trapezoid name for fdasrsf on NumPy < 2."""
    if not hasattr(np, "trapezoid"):
        # fdasrsf 2.6.9 imports numpy.trapezoid even when used with NumPy 1.x.
        setattr(np, "trapezoid", np.trapz)


def _elastic_alignment_array_dp(
    template_data: np.ndarray,
    q_data: np.ndarray,
    eval_points: np.ndarray,
    penalty: float,
    grid_dim: int,
) -> np.ndarray:
    """Compatibility fallback when fdasrsf's default DP2 routine fails."""
    del grid_dim
    _ensure_fdasrsf_numpy_compatibility()
    from fdasrsf.utility_functions import optimum_reparam

    return optimum_reparam(
        np.ascontiguousarray(template_data.T),
        np.ascontiguousarray(eval_points),
        np.ascontiguousarray(q_data.T),
        method="DP",
        lam=penalty,
    ).T


def _patch_skfda_elastic_alignment_to_dp() -> None:
    """Switch both skfda Fisher-Rao call sites from DP2 to classic DP."""
    from skfda.exploratory.stats import _fisher_rao as stats_fisher_rao
    from skfda.preprocessing.registration import _fisher_rao as registration_fisher_rao

    stats_fisher_rao._elastic_alignment_array = _elastic_alignment_array_dp
    registration_fisher_rao._elastic_alignment_array = _elastic_alignment_array_dp


def _elastic_align_matrix(smoothed: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """Elastic-time-align equally sampled curves with Fisher-Rao registration."""
    if smoothed.shape[0] == 1:
        return smoothed.copy()

    _ensure_fdasrsf_numpy_compatibility()
    try:
        from skfda import FDataGrid
        from skfda.preprocessing.registration import FisherRaoElasticRegistration
    except ImportError as exc:
        raise RuntimeError(
            "Elastic alignment requires scikit-fda and fdasrsf. "
            "Install both packages before running this calibration."
        ) from exc

    functional_data = FDataGrid(data_matrix=smoothed, grid_points=grid)
    registration = FisherRaoElasticRegistration()
    try:
        aligned_fd = registration.fit_transform(functional_data)
    except (ImportError, RuntimeError, TypeError, ValueError) as first_error:
        LOGGER.warning(
            "Default Fisher-Rao alignment failed (%s: %s); retrying with fdasrsf classic DP.",
            type(first_error).__name__,
            first_error,
        )
        try:
            _patch_skfda_elastic_alignment_to_dp()
            aligned_fd = FisherRaoElasticRegistration().fit_transform(functional_data)
        except Exception as fallback_error:
            raise RuntimeError(
                "Fisher-Rao elastic registration failed with both DP2 and DP."
            ) from fallback_error

    aligned = np.asarray(aligned_fd.data_matrix, dtype=float)
    if aligned.ndim == 3 and aligned.shape[-1] == 1:
        aligned = aligned[..., 0]
    aligned = np.squeeze(aligned)
    if aligned.ndim == 1:
        aligned = aligned[np.newaxis, :]
    if aligned.shape != smoothed.shape:
        raise RuntimeError(
            f"Elastic registration returned shape {aligned.shape}; expected {smoothed.shape}."
        )
    if not np.isfinite(aligned).all():
        raise RuntimeError("Elastic registration returned NaN or infinite values.")
    return aligned


def _validate_quantiles(name: str, quantiles: Sequence[float]) -> tuple[float, float]:
    if len(quantiles) != 2:
        raise ValueError(f"{name} must contain exactly two values.")
    low, high = float(quantiles[0]), float(quantiles[1])
    if not 0.0 <= low < high <= 1.0:
        raise ValueError(f"Invalid {name}: {(low, high)}")
    return low, high


def extract_constraints(
    data_list: Sequence[Sequence[float]],
    dim: Literal["entropy", "insight"],
    save_path: str | Path | None = None,
    amp_quantiles: Sequence[float] = AMPLITUDE_QUANTILES,
    slope_quantiles: Sequence[float] = SLOPE_QUANTILES,
    return_plot_data: bool = False,
    target_points: int = TARGET_POINTS,
    elastic_alignment: bool = True,
) -> dict[str, list[float]] | tuple[dict[str, list[float]], dict[str, np.ndarray]]:
    """Resample, smooth, align, and summarize one collection of curves."""
    if dim not in DIMENSIONS:
        raise ValueError(f"Unsupported dimension {dim!r}; expected one of {DIMENSIONS}.")
    if len(data_list) == 0:
        raise ValueError(f"No curve data was supplied for dim={dim}.")

    amp_low_q, amp_high_q = _validate_quantiles("amp_quantiles", amp_quantiles)
    slope_low_q, slope_high_q = _validate_quantiles("slope_quantiles", slope_quantiles)

    # This is the requested global stretch/compression step.  Curves in
    # all_raw_scores.json currently range from 41 to 61 points; each is mapped
    # from its own normalized time axis to the same target grid.
    matrix = np.vstack([resample_curve(curve, target_points=target_points) for curve in data_list])
    grid = np.linspace(0.0, 1.0, target_points)
    smoothed = np.vstack([_savgol_smooth(curve) for curve in matrix])
    aligned = _elastic_align_matrix(smoothed, grid) if elastic_alignment else smoothed.copy()

    mean_curve = np.mean(aligned, axis=0)
    amp_low = np.quantile(aligned, amp_low_q, axis=0)
    amp_high = np.quantile(aligned, amp_high_q, axis=0)

    slopes = np.diff(aligned, axis=1)
    mean_slope = np.diff(mean_curve)
    slope_deviation = slopes - mean_slope
    dev_low = _savgol_smooth(
        np.quantile(slope_deviation, slope_low_q, axis=0),
        window=SLOPE_SMOOTH_WINDOW,
        polyorder=SLOPE_SMOOTH_POLYORDER,
    )
    dev_high = _savgol_smooth(
        np.quantile(slope_deviation, slope_high_q, axis=0),
        window=SLOPE_SMOOTH_WINDOW,
        polyorder=SLOPE_SMOOTH_POLYORDER,
    )

    # Direct slope quantiles are retained for the third diagnostic PNG.  The
    # controller-compatible JSON stores deviations around mean_slope instead.
    direct_slope_low = _savgol_smooth(
        np.quantile(slopes, slope_low_q, axis=0),
        window=SLOPE_SMOOTH_WINDOW,
        polyorder=SLOPE_SMOOTH_POLYORDER,
    )
    direct_slope_high = _savgol_smooth(
        np.quantile(slopes, slope_high_q, axis=0),
        window=SLOPE_SMOOTH_WINDOW,
        polyorder=SLOPE_SMOOTH_POLYORDER,
    )

    constraints = {
        "mean_curve": mean_curve.tolist(),
        "amp_low": amp_low.tolist(),
        "amp_high": amp_high.tolist(),
        "mean_slope": mean_slope.tolist(),
        "dev_low": dev_low.tolist(),
        "dev_high": dev_high.tolist(),
    }
    plot_data = {
        "matrix": matrix,
        "smoothed": smoothed,
        "aligned": aligned,
        "grid": grid,
        "mean_curve": mean_curve,
        "amp_low": amp_low,
        "amp_high": amp_high,
        "slope_grid": grid[:-1],
        "mean_slope": mean_slope,
        "slope_low": mean_slope + dev_low,
        "slope_high": mean_slope + dev_high,
        "direct_slope_low": direct_slope_low,
        "direct_slope_high": direct_slope_high,
    }

    if save_path is not None:
        plot_dimension_diagnostics(plot_data, dim, Path(save_path) / f"{dim}_png")
    if return_plot_data:
        return constraints, plot_data
    return constraints


def save_constraints_file(
    constraints: Mapping[str, Sequence[float]],
    dim: Literal["entropy", "insight"],
    output_dir: str | Path,
) -> Path:
    """Write one controller-compatible constraint JSON file."""
    save_dir = Path(output_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    save_path = save_dir / f"{dim}.json"
    with save_path.open("w", encoding="utf-8") as file:
        json.dump(constraints, file, ensure_ascii=False, indent=4)
        file.write("\n")
    LOGGER.info("Saved %s constraints: %s", dim, save_path)
    return save_path


def _get_pyplot():
    import matplotlib

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt

    return plt


def _plot_curve_collection(ax: Any, grid: np.ndarray, curves: np.ndarray) -> None:
    colors = _get_pyplot().get_cmap("tab20")(np.linspace(0.0, 1.0, 20))
    for index, curve in enumerate(curves):
        ax.plot(grid, curve, color=colors[index % len(colors)], alpha=0.18, linewidth=0.7)


def _style_axis(ax: Any) -> None:
    ax.grid(axis="y", color="#d0d0d0", linewidth=0.45, alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0.0, 1.0)


def plot_dimension_diagnostics(
    plot_data: Mapping[str, np.ndarray],
    dim: Literal["entropy", "insight"],
    output_dir: str | Path,
) -> list[Path]:
    """Create the four historical per-dimension PNG diagnostics."""
    plt = _get_pyplot()
    save_dir = Path(output_dir).expanduser().resolve()
    save_dir.mkdir(parents=True, exist_ok=True)
    grid = np.asarray(plot_data["grid"])
    slope_grid = np.asarray(plot_data["slope_grid"])
    output_paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curve_collection(ax, grid, np.asarray(plot_data["matrix"]))
    ax.set_title(f"Resampled Raw Curves of {dim.title()}")
    ax.set_xlabel("Normalized story position")
    ax.set_ylabel("Value")
    _style_axis(ax)
    path = save_dir / "01_raw_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    _plot_curve_collection(ax, grid, np.asarray(plot_data["aligned"]))
    ax.plot(grid, plot_data["mean_curve"], color="#d58a00", linewidth=2.2, label="Mean curve")
    ax.fill_between(
        grid,
        plot_data["amp_low"],
        plot_data["amp_high"],
        color="#0072b2",
        alpha=0.22,
        linewidth=0,
        label="Amplitude bounds",
    )
    ax.set_title(f"Aligned Curves and Amplitude Bounds of {dim.title()}")
    ax.set_xlabel("Normalized story position")
    ax.set_ylabel("Value")
    ax.legend()
    _style_axis(ax)
    path = save_dir / "02_aligned_amp_bounds.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(slope_grid, plot_data["direct_slope_low"], label="Slope lower")
    ax.plot(slope_grid, plot_data["direct_slope_high"], label="Slope upper")
    ax.fill_between(
        slope_grid,
        plot_data["direct_slope_low"],
        plot_data["direct_slope_high"],
        alpha=0.25,
    )
    ax.axhline(0.0, color="#777777", linewidth=0.6)
    ax.set_title(f"First-Difference Bounds of {dim.title()}")
    ax.set_xlabel("Normalized story position")
    ax.set_ylabel("Slope per point")
    ax.legend()
    _style_axis(ax)
    path = save_dir / "03_slope_bounds.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(
        slope_grid,
        plot_data["mean_slope"],
        color="#0c86c6",
        linewidth=2.2,
        label="Mean slope",
    )
    ax.fill_between(
        slope_grid,
        plot_data["slope_low"],
        plot_data["slope_high"],
        color="#79add2",
        alpha=0.35,
        linewidth=0,
        label="Mean slope + deviation bounds",
    )
    ax.axhline(0.0, color="#777777", linewidth=0.6)
    ax.set_title(f"Mean Slope and Deviation Bounds of {dim.title()}")
    ax.set_xlabel("Normalized story position")
    ax.set_ylabel("Slope per point")
    ax.legend()
    _style_axis(ax)
    path = save_dir / "04_slope_bounds.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    output_paths.append(path)

    LOGGER.info("Saved %s diagnostic plots in %s", dim, save_dir)
    return output_paths


def plot_combined_entropy_insight_pdf(
    results_by_dim: Mapping[str, Mapping[str, np.ndarray]],
    save_path: str | Path,
) -> Path:
    """Create a compact two-row summary of both calibrated dimensions."""
    plt = _get_pyplot()
    figure, axes = plt.subplots(2, 3, figsize=(11.0, 6.8), squeeze=False)
    column_titles = ("Resampled raw curves", "Elastic alignment", "Slope bounds")
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title)

    for row, dim in enumerate(DIMENSIONS):
        data = results_by_dim[dim]
        grid = np.asarray(data["grid"])
        slope_grid = np.asarray(data["slope_grid"])

        _plot_curve_collection(axes[row, 0], grid, np.asarray(data["matrix"]))
        _plot_curve_collection(axes[row, 1], grid, np.asarray(data["aligned"]))
        axes[row, 1].plot(grid, data["mean_curve"], color="#d58a00", linewidth=1.8)
        axes[row, 1].fill_between(
            grid,
            data["amp_low"],
            data["amp_high"],
            color="#0072b2",
            alpha=0.22,
            linewidth=0,
        )
        axes[row, 2].plot(
            slope_grid,
            data["mean_slope"],
            color="#0c86c6",
            linewidth=1.8,
        )
        axes[row, 2].fill_between(
            slope_grid,
            data["slope_low"],
            data["slope_high"],
            color="#daa807",
            alpha=0.25,
            linewidth=0,
        )
        axes[row, 2].axhline(0.0, color="#777777", linewidth=0.5)

        axes[row, 0].set_ylabel(f"{dim.title()} value")
        axes[row, 2].set_ylabel("Slope per point")
        for axis in axes[row]:
            axis.set_xlabel("Normalized story position")
            _style_axis(axis)

    figure.suptitle("Entropy and Insight Calibration", fontsize=14)
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))
    output_path = Path(save_path).expanduser().resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, format="pdf", bbox_inches="tight")
    plt.close(figure)
    LOGGER.info("Saved combined calibration figure: %s", output_path)
    return output_path


def save_constraints(
    data_list: Sequence[Sequence[float]],
    dim: Literal["entropy", "insight"],
    save_path: str | Path,
    target_points: int = TARGET_POINTS,
) -> dict[str, list[float]]:
    """Backward-compatible helper that writes one JSON and its four PNGs."""
    constraints, plot_data = extract_constraints(
        data_list,
        dim,
        target_points=target_points,
        return_plot_data=True,
    )
    save_constraints_file(constraints, dim, save_path)
    plot_dimension_diagnostics(plot_data, dim, Path(save_path) / f"{dim}_png")
    return constraints


def fetch_bound_of_dim_cur(
    dim: Literal["entropy", "insight"],
) -> dict[str, list[float]]:
    """Backward-compatible one-dimension entry point using default paths."""
    raw_scores = load_raw_scores(DEFAULT_INPUT_PATH)
    curves = collect_dim_curves(raw_scores, dim)
    return save_constraints(curves, dim, DEFAULT_OUTPUT_DIR)


def run_entropy_insight_analysis(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    target_points: int = TARGET_POINTS,
    elastic_alignment: bool = True,
) -> dict[str, Any]:
    """Run the complete calibration and return a manifest of written files."""
    resolved_input = Path(input_path).expanduser().resolve()
    resolved_output = Path(output_dir).expanduser().resolve()
    raw_scores = load_raw_scores(resolved_input)
    resolved_output.mkdir(parents=True, exist_ok=True)

    plot_results: dict[str, dict[str, np.ndarray]] = {}
    manifest: dict[str, Any] = {
        "input": str(resolved_input),
        "output_dir": str(resolved_output),
        "target_points": target_points,
        "elastic_alignment": elastic_alignment,
        "dimensions": {},
    }

    for dim in DIMENSIONS:
        curves = collect_dim_curves(raw_scores, dim)
        LOGGER.info(
            "Processing %s: %d curves, original lengths %d-%d, target length %d",
            dim,
            len(curves),
            min(len(curve) for curve in curves),
            max(len(curve) for curve in curves),
            target_points,
        )
        constraints, plot_data = extract_constraints(
            curves,
            dim,
            target_points=target_points,
            elastic_alignment=elastic_alignment,
            return_plot_data=True,
        )
        json_path = save_constraints_file(constraints, dim, resolved_output)
        png_paths = plot_dimension_diagnostics(
            plot_data,
            dim,
            resolved_output / f"{dim}_png",
        )
        plot_results[dim] = plot_data
        manifest["dimensions"][dim] = {
            "curve_count": len(curves),
            "json": str(json_path),
            "png": [str(path) for path in png_paths],
        }

    combined_path = plot_combined_entropy_insight_pdf(
        plot_results,
        resolved_output / COMBINED_FIGURE_NAME,
    )
    manifest["combined_pdf"] = str(combined_path)
    return manifest


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Stretch raw entropy/insight curves to a common grid, apply "
            "Fisher-Rao elastic registration, and write calibration JSON/plots."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT_PATH,
        help=f"Raw score JSON (default: {DEFAULT_INPUT_PATH})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Result directory (default: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--target-points",
        type=int,
        default=TARGET_POINTS,
        help=f"Number of points after linear stretching (default: {TARGET_POINTS})",
    )
    parser.add_argument(
        "--no-elastic-alignment",
        action="store_true",
        help="Only linearly resample and smooth; skip Fisher-Rao time alignment.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    manifest = run_entropy_insight_analysis(
        input_path=args.input,
        output_dir=args.output_dir,
        target_points=args.target_points,
        elastic_alignment=not args.no_elastic_alignment,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
