"""
Raw (unnormalized) interior cylindrical-harmonic (CH) gravity model.

One implementation of the CH machinery that the scripts in ``fitting/`` used to
copy into each file: the cylinder geometry, point sampling, frame changes,
least-squares design matrices for acceleration and potential, forward
evaluation from fitted coefficients, polyhedron / mascon truth models and
trajectory propagation.  The normalized basis of the density scripts lives in
``ch_normalized.py``; this module is the original basis of the CMDA / ASC work.

Model
-----
In the cylinder's local frame (origin at the centre of the base, z along the
axis; rho, phi, z the cylindrical coordinates) the potential is

    V(rho, phi, z) = sum_{m=0}^{n_m-1} sum_{n=1}^{n_n}  w_m exp(-k_mn z / Ra)
                     J_m(k_mn rho / Ra) [A_mn cos(m phi) + B_mn sin(m phi)]

with k_mn the n-th positive zero of the Bessel function J_m, Ra = alpha * R
(R the cylinder radius, alpha the radial scaling) and w_m = exp(-beta m)
(beta = 0 gives the raw basis; ``fitting/ch_fit_norm.py`` uses beta > 0).

Coefficient layout
------------------
Every routine uses one flat parameter vector p of length 2 n_n n_m:

    p[2 i] = A_mn,  p[2 i + 1] = B_mn,  i = m n_n + (n - 1),

i.e. m is the slow index and A, B alternate.  B_0n multiply sin(0) = 0, so they
are unobservable; ``zero_b0n`` sets them to zero after a fit.

Frames
------
``rotation`` maps body-frame vectors to the local frame as row vectors:
local = (x - center) @ rotation.T, and body = local @ rotation + center.

Numerics
--------
The arithmetic of every routine reproduces, operation for operation, the code
it replaces, so the refactored scripts give the same numbers as before.  The
loops over the modes (m, n) are kept; the loop over the points is vectorized.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import jn_zeros, jv as BesselJ, jvp as BesselJp

# Guard against division by zero on the cylinder axis (rho = 0) in dV/dphi.
RHO_EPS = 1e-14


# ═══════════════════════════════════════════════════════════════════════════
# Geometry
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Cylinder:
    """
    Cylinder on which the CH expansion is defined.

    Attributes:
        center: (3,) centre of the cylinder base, body frame [LU].
        radius: cylinder radius R [LU].
        height: cylinder height [LU].
        rotation: (3, 3) body -> local rotation (row-vector convention, see
            the module docstring); identity puts the axis along body z.
        alpha: radial scaling of the basis, Ra = alpha * R.
        beta: per-order weight exp(-beta m) of the basis (0 = raw basis).
    """

    center: np.ndarray
    radius: float
    height: float
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    alpha: float = 100.0
    beta: float = 0.0

    @property
    def R_alpha(self) -> float:
        """Scaled radius Ra = alpha * R that sets the radial wavenumbers k_mn / Ra."""
        return self.alpha * self.radius

    def order_weight(self, m: int) -> float:
        """Weight w_m = 1 / exp(beta m) of order m (exactly 1.0 when beta = 0)."""
        return 1.0 / np.exp(self.beta * m)


@lru_cache(maxsize=None)
def _bessel_zeros_cached(m: int, n_n: int) -> np.ndarray:
    """First n_n positive zeros of J_m (cached; computing them is the slow part)."""
    return jn_zeros(m, n_n)


def bessel_zero(m: int, n: int) -> float:
    """
    n-th positive zero k_mn of the Bessel function J_m (n counted from 1).

    scipy's jn_zeros returns the same value for the n-th zero whatever the
    number of zeros requested, so one cached table per order serves every n.
    """
    return float(_bessel_zeros_cached(m, max(n, 25))[n - 1])


def to_local(cyl: Cylinder, points: np.ndarray):
    """
    Cylindrical coordinates of body-frame points in the cylinder's local frame.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions.

    Returns:
        rho, phi, z: (N,) radial distance, azimuth [rad] and height above the base.
    """
    local = (points - cyl.center) @ cyl.rotation.T  # translate, then rotate
    rho = np.sqrt(local[:, 0] ** 2 + local[:, 1] ** 2)
    phi = np.arctan2(local[:, 1], local[:, 0])
    return rho, phi, local[:, 2]


def sample_points(cyl: Cylinder, num_points: int, seed: int = 1, legacy_rng: bool = True) -> np.ndarray:
    """
    Points uniformly distributed in the volume of the cylinder.

    Args:
        cyl: the cylinder.
        num_points: number of points.
        seed: random seed (fixed, for reproducible datasets).
        legacy_rng: True re-seeds NumPy's global generator (np.random.seed), as
            the original fitting scripts did; False uses np.random.default_rng.
            The two give different point sets for the same seed.

    Returns:
        (num_points, 3) body-frame positions.
    """
    if legacy_rng:
        np.random.seed(seed)
        uniform = np.random.uniform
    else:
        uniform = np.random.default_rng(seed).uniform
    theta = uniform(0, 2 * np.pi, num_points)  # azimuth
    r = np.sqrt(uniform(0, cyl.radius**2, num_points))  # sqrt: uniform in area
    z = uniform(0, cyl.height, num_points)  # height above the base
    local = np.column_stack((r * np.cos(theta), r * np.sin(theta), z))
    return local @ cyl.rotation.T + cyl.center  # local -> body frame


# ═══════════════════════════════════════════════════════════════════════════
# Frame changes of accelerations
# ═══════════════════════════════════════════════════════════════════════════


def cart_to_cyl_acc(cyl: Cylinder, points: np.ndarray, acc: np.ndarray) -> np.ndarray:
    """
    Body-frame Cartesian accelerations -> local cylindrical components.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions where the accelerations act.
        acc: (N, 3) body-frame Cartesian accelerations.

    Returns:
        (N, 3) components [a_rho, a_phi, a_z] in the local frame.
    """
    _, phi, _ = to_local(cyl, points)
    acc_local = acc @ cyl.rotation.T  # body -> local axes
    a_x, a_y, a_z = acc_local[:, 0], acc_local[:, 1], acc_local[:, 2]
    a_rho = a_x * np.cos(phi) + a_y * np.sin(phi)
    a_phi = -a_x * np.sin(phi) + a_y * np.cos(phi)
    return np.column_stack((a_rho, a_phi, a_z))


def cyl_to_cart_acc(cyl: Cylinder, points: np.ndarray, acc_cyl: np.ndarray) -> np.ndarray:
    """
    Local cylindrical acceleration components -> body-frame Cartesian vectors.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions where the accelerations act.
        acc_cyl: (N, 3) components [a_rho, a_phi, a_z].

    Returns:
        (N, 3) body-frame Cartesian accelerations.
    """
    _, phi, _ = to_local(cyl, points)
    a_rho, a_phi, a_z = acc_cyl[:, 0], acc_cyl[:, 1], acc_cyl[:, 2]
    a_x = a_rho * np.cos(phi) - a_phi * np.sin(phi)
    a_y = a_rho * np.sin(phi) + a_phi * np.cos(phi)
    return np.column_stack((a_x, a_y, a_z)) @ cyl.rotation  # local -> body axes


# ═══════════════════════════════════════════════════════════════════════════
# Design matrices and least squares
# ═══════════════════════════════════════════════════════════════════════════


def acc_system(cyl: Cylinder, points: np.ndarray, acc_cyl: np.ndarray, n_n: int, n_m: int):
    """
    Least-squares system for the cylindrical acceleration components.

    Rows come in triplets per point (a_rho, a_phi, a_z); columns follow the
    coefficient layout of the module docstring.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions.
        acc_cyl: (N, 3) observed [a_rho, a_phi, a_z] (zeros if only A is needed).
        n_n, n_m: number of radial (n) and azimuthal (m) terms.

    Returns:
        A: (3N, 2 n_n n_m) design matrix.
        b: (3N,) observations, row-major flattening of acc_cyl.
    """
    rho, phi, z = to_local(cyl, points)
    A = np.zeros((3 * len(points), 2 * n_n * n_m))
    b = acc_cyl.flatten(order="C")  # [a_rho_0, a_phi_0, a_z_0, a_rho_1, ...]
    Ra = cyl.R_alpha

    idx = 0
    for m in range(n_m):
        w = cyl.order_weight(m)
        for n in range(1, n_n + 1):
            k = bessel_zero(m, n)
            J = BesselJ(m, k / Ra * rho)
            Jp = BesselJp(m, k / Ra * rho)
            exp_term = np.exp(-k / Ra * z)
            cos_m, sin_m = np.cos(m * phi), np.sin(m * phi)

            # Gradient of the (m, n) mode, without its angular factor
            dV_drho = (k / Ra) * exp_term * Jp
            dV_dphi = exp_term * J * (m / (rho + RHO_EPS))  # (1/rho) dV/dphi
            dV_dz = (-k / Ra) * exp_term * J

            A[0::3, idx] = w * dV_drho * cos_m  # a_rho, A_mn
            A[0::3, idx + 1] = w * dV_drho * sin_m  # a_rho, B_mn
            A[1::3, idx] = w * dV_dphi * -sin_m  # a_phi, A_mn
            A[1::3, idx + 1] = w * dV_dphi * cos_m  # a_phi, B_mn
            A[2::3, idx] = w * dV_dz * cos_m  # a_z, A_mn
            A[2::3, idx + 1] = w * dV_dz * sin_m  # a_z, B_mn
            idx += 2
    return A, b


def pot_system(cyl: Cylinder, points: np.ndarray, pot: np.ndarray, n_n: int, n_m: int):
    """
    Least-squares system for the potential.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions.
        pot: (N,) observed potential (zeros if only A is needed).
        n_n, n_m: number of radial (n) and azimuthal (m) terms.

    Returns:
        A: (N, 2 n_n n_m) design matrix.
        b: (N,) observations (pot itself).
    """
    rho, phi, z = to_local(cyl, points)
    A = np.zeros((len(points), 2 * n_n * n_m))
    Ra = cyl.R_alpha

    idx = 0
    for m in range(n_m):
        w = cyl.order_weight(m)
        for n in range(1, n_n + 1):
            k = bessel_zero(m, n)
            exp_term = np.exp(-k * z / Ra)
            J = BesselJ(m, k * rho / Ra)
            A[:, idx] = exp_term * J * np.cos(m * phi) * w  # A_mn
            A[:, idx + 1] = exp_term * J * np.sin(m * phi) * w  # B_mn
            idx += 2
    return A, pot


def zero_b0n(params: np.ndarray, n_n: int) -> np.ndarray:
    """Set the unobservable B_0n (m = 0 sine terms) to zero, in place; returns params."""
    for n in range(n_n):
        params[2 * n + 1] = 0.0
    return params


def stacked_system(cyl, points, acc_cyl, pot, n_n, n_m):
    """
    Joint acceleration + potential system (acceleration rows first).

    Args:
        cyl, points, n_n, n_m: as in acc_system.
        acc_cyl: (N, 3) observed cylindrical accelerations.
        pot: (N,) observed potential.

    Returns:
        aug_A: (4N, 2 n_n n_m) stacked design matrix.
        aug_b: (4N,) stacked observations.
    """
    A_acc, b_acc = acc_system(cyl, points, acc_cyl, n_n, n_m)
    A_pot, b_pot = pot_system(cyl, points, pot, n_n, n_m)
    return np.vstack([A_acc, A_pot]), np.hstack([b_acc, b_pot])


def fit_acc_pot(cyl, points, acc_cyl, pot, n_n, n_m, enforce_b0n=True) -> np.ndarray:
    """
    Unweighted least-squares fit of the CH coefficients to acceleration and potential.

    Args:
        cyl, points, acc_cyl, pot, n_n, n_m: as in stacked_system.
        enforce_b0n: zero the unobservable B_0n after the solve.

    Returns:
        (2 n_n n_m,) fitted coefficients.
    """
    aug_A, aug_b = stacked_system(cyl, points, acc_cyl, pot, n_n, n_m)
    params = np.linalg.lstsq(aug_A, aug_b, rcond=None)[0]
    return zero_b0n(params, n_n) if enforce_b0n else params


# ═══════════════════════════════════════════════════════════════════════════
# Forward model from coefficients
# ═══════════════════════════════════════════════════════════════════════════


def acc_from_params(cyl: Cylinder, points: np.ndarray, params: np.ndarray, n_n: int, n_m: int) -> np.ndarray:
    """
    CH acceleration at points, in local cylindrical components.

    Args:
        cyl: the cylinder.
        points: (N, 3) body-frame positions.
        params: (2 n_n n_m,) coefficients.
        n_n, n_m: truncation the coefficients were fitted with.

    Returns:
        (N, 3) [a_rho, a_phi, a_z].
    """
    rho, phi, z = to_local(cyl, points)
    acc = np.zeros((len(points), 3))
    Ra = cyl.R_alpha

    idx = 0
    for m in range(n_m):
        w = cyl.order_weight(m)
        for n in range(1, n_n + 1):
            k = bessel_zero(m, n)
            exp_term = np.exp(-k * z / Ra)
            J = BesselJ(m, k * rho / Ra)
            Jp = BesselJp(m, k * rho / Ra)
            cos_m, sin_m = np.cos(m * phi), np.sin(m * phi)

            # Gradient of the (m, n) mode, without its angular factor
            dV_drho = (k / Ra) * exp_term * Jp
            dV_dphi = (m / (rho + RHO_EPS)) * exp_term * J
            dV_dz = (-k / Ra) * exp_term * J

            # A_mn multiplies (cos, -sin, cos), B_mn multiplies (sin, cos, sin)
            acc[:, 0] += w * dV_drho * params[idx] * cos_m + w * dV_drho * params[idx + 1] * sin_m
            acc[:, 1] += w * dV_dphi * params[idx] * -sin_m + w * dV_dphi * params[idx + 1] * cos_m
            acc[:, 2] += w * dV_dz * params[idx] * cos_m + w * dV_dz * params[idx + 1] * sin_m
            idx += 2
    return acc


def acc_cart_fn(cyl: Cylinder, params: np.ndarray, n_n: int, n_m: int):
    """
    Function position (3,) -> body-frame Cartesian CH acceleration (3,), for propagation.

    The coefficient array is captured by reference: in-place edits to it
    (e.g. zero_b0n) are seen by the returned function.
    """

    def acceleration(position):
        """Acceleration (3,) at one body-frame position (3,)."""
        p = np.array([position])  # one point, (1, 3)
        a_rho, a_phi, a_z = acc_from_params(cyl, p, params, n_n, n_m)[0]
        return cyl_to_cart_acc(cyl, p, np.array([[a_rho, a_phi, a_z]]))[0]

    return acceleration


def pack(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """(n_m, n_n) coefficient matrices A_mn, B_mn -> flat parameter vector."""
    n_m, n_n = A.shape
    params = np.zeros(2 * n_m * n_n)
    params[0::2] = A.ravel()  # m-major, as in the module's layout
    params[1::2] = B.ravel()
    return params


def unpack(params: np.ndarray, n_n: int, n_m: int, verbose: bool = False):
    """
    Flat parameter vector -> (n_m, n_n) matrices A_mn, B_mn (column n-1 holds degree n).

    Args:
        params: (2 n_n n_m,) coefficients.
        n_n, n_m: truncation.
        verbose: print every coefficient in scientific notation.

    Returns:
        A, B: (n_m, n_n) arrays.
    """
    A = params[0::2].reshape(n_m, n_n).copy()
    B = params[1::2].reshape(n_m, n_n).copy()
    if verbose:
        print("Fitted Parameters (in scientific notation):")
        for m in range(n_m):
            for n in range(1, n_n + 1):
                print(f"  A[m={m}, n={n}] = {A[m, n - 1]:.6e}")
                print(f"  B[m={m}, n={n}] = {B[m, n - 1]:.6e}")
    return A, B


# ═══════════════════════════════════════════════════════════════════════════
# Truth models: constant-density polyhedron and point-mass mascons
# ═══════════════════════════════════════════════════════════════════════════


def polyhedron(vertices, faces, density: float = 1.0):
    """
    Constant-density polyhedral gravity evaluator (polyhedral-gravity package).

    Returns:
        GravityEvaluable: call it as ev(computation_points=p, parallel=False)
        -> (potential, acceleration, tensor).
    """
    from polyhedral_gravity import GravityEvaluable, Polyhedron, PolyhedronIntegrity

    body = Polyhedron(
        polyhedral_source=(np.asarray(vertices), np.asarray(faces)),
        density=density,
        integrity_check=PolyhedronIntegrity.DISABLE,  # meshes are known to be closed
    )
    return GravityEvaluable(body)


def sample_gravity(evaluable, points: np.ndarray, desc: str = "Evaluating gravity at points") -> dict:
    """
    Polyhedral potential, acceleration and gravity-gradient tensor at points.

    Args:
        evaluable: a GravityEvaluable (see polyhedron).
        points: (N, 3) body-frame positions.
        desc: progress-bar label.

    Returns:
        dict with "points" (N, 3), "potential" (N,), "acceleration" (N, 3)
        and "tensor" (N, 6), the layout the fitting scripts save to npz.
    """
    from tqdm import tqdm

    pot, acc, ten = [], [], []
    for point in tqdm(points, desc=desc):
        V, a, T = evaluable(computation_points=point, parallel=False)  # one point at a time
        pot.append(V)
        acc.append(a)
        ten.append(T)
    return {
        "points": np.array(list(points)),
        "potential": np.array(pot),
        "acceleration": np.array(acc),
        "tensor": np.array(ten),
    }


def eval_polyhedron(vertices, faces, density: float, points: np.ndarray, parallel: bool = False):
    """
    Polyhedral potential and acceleration at points (builds the evaluator each call).

    Returns:
        pot: (N,) potential.  acc: (N, 3) body-frame acceleration.
    """
    ev = polyhedron(vertices, faces, density)
    pot = np.zeros(len(points), float)
    acc = np.zeros((len(points), 3), float)
    for i, p in enumerate(points):
        V, a, _ = ev(computation_points=p, parallel=parallel)
        pot[i] = float(np.squeeze(V))
        acc[i] = np.squeeze(a)
    return pot, acc


def poly_acc_fn(evaluable):
    """Function position (3,) -> polyhedral acceleration (3,), for propagation."""

    def acceleration(position):
        """Acceleration (3,) at one body-frame position (3,)."""
        _, a, _ = evaluable(computation_points=position, parallel=False)
        return a

    return acceleration


def mascon_potential_acc(points: np.ndarray, r_m: np.ndarray, mu: float, softening: float = 0.0):
    """
    Point-mass potential V = -mu / r and its gradient a = mu (x - r_m) / r^3 (the sign
    convention of the inversion scripts that use it).

    Args:
        points: (N, 3) field points.
        r_m: (3,) mascon position.
        mu: gravitational parameter of the mascon.
        softening: Plummer softening length added in quadrature to r.

    Returns:
        V: (N,) potential.  a: (N, 3) acceleration.
    """
    dr = points - r_m[None, :]
    r = np.sqrt(np.sum(dr * dr, axis=1) + softening**2)
    V = -mu / (r + 1e-30)  # the 1e-30 only matters at r = 0
    a = mu * dr / (r[:, None] ** 3 + 1e-30)
    return V, a


# ═══════════════════════════════════════════════════════════════════════════
# Trajectories
# ═══════════════════════════════════════════════════════════════════════════


def propagate(r0, v0, acc_fn, t_eval, method="RK45", rtol=1e-12, atol=1e-12):
    """
    Propagate a ballistic trajectory x'' = acc_fn(x) in the body frame.

    Args:
        r0, v0: (3,) initial position and velocity.
        acc_fn: function position (3,) -> acceleration (3,).
        t_eval: output epochs; the integration runs from t_eval[0] to t_eval[-1].
        method, rtol, atol: solve_ivp settings.

    Returns:
        t: (K,) epochs.  y: (6, K) states [x, y, z, vx, vy, vz].
        A NaN acceleration makes the state derivative NaN, which stops the solver.
    """

    def dynamics(t, state):
        """State derivative [v, a(r)]; all NaN if the acceleration is NaN."""
        a = acc_fn(state[:3])
        if np.any(np.isnan(a)):
            return np.full(6, np.nan)
        return np.hstack((state[3:], a))

    sol = solve_ivp(
        dynamics,
        t_span=(t_eval[0], t_eval[-1]),
        y0=np.hstack((r0, v0)),
        method=method,
        t_eval=t_eval,
        rtol=rtol,
        atol=atol,
    )
    return sol.t, sol.y


def fit_and_propagate(cyl, points, acc_cyl, pot, n_n, n_m, r0, v0, t_eval, **kw):
    """
    Fit an (n_n, n_m) CH model to acceleration + potential, then propagate with it.

    Args:
        cyl, points, acc_cyl, pot, n_n, n_m: as in fit_acc_pot.
        r0, v0, t_eval: as in propagate; **kw goes to propagate.

    Returns:
        t, y: as in propagate.
    """
    params = fit_acc_pot(cyl, points, acc_cyl, pot, n_n, n_m)
    return propagate(r0, v0, acc_cart_fn(cyl, params, n_n, n_m), t_eval, **kw)
