import numpy as np

from .ensemble_generators import generate_qexp_undirected_configuration_ensemble_fast
from .network_properties import mean_clustering_ensemble
from .cache import load_ensemble, save_ensemble


def fit_qexp_shift_fast(
    target_density,
    r,
    lagrange_multipliers,
    num_nodes,
    num_samples=100,
    shift_min=-1,
    shift_max=10,
    initial_num_edges=100,
    skip_first_samples=10,
    max_iterations=30,
    precision=1e-3,
    progress_bar=True,
):
    """Binary-search for the Lagrange multiplier shift that produces a target link density.

    Parameters
    ----------
    target_density : float
        Desired network density (between 0 and 1).
    r : float
        r parameter (r = (1-q) * N*(N-1)/2).
    lagrange_multipliers : array-like
        Per-node Lagrange multipliers (thetas).
    num_nodes : int
        Number of nodes.
    num_samples : int
        Ensemble size used for density estimation at each iteration.
    shift_min, shift_max : float
        Initial search bracket for the scalar shift.
    initial_num_edges : int
        Starting edge count for the Metropolis chain.
    skip_first_samples : int
        Burn-in samples to discard.
    max_iterations : int
        Maximum binary-search iterations.
    precision : float
        Convergence threshold on |density - target_density|.
    progress_bar : bool
        Show tqdm progress bars during ensemble generation.

    Returns
    -------
    shift : float
        Optimal shift value found.
    converged : bool
        Whether precision was reached within max_iterations.
    """
    q = 1 - r / (num_nodes * (num_nodes - 1) / 2)
    print(f"r = {r}, q = {q}")

    shifted_min = lagrange_multipliers + shift_min
    ensemble_min = generate_qexp_undirected_configuration_ensemble_fast(
        q, shifted_min, num_nodes, 100, initial_num_edges, progress_bar=progress_bar
    )
    density_min = np.mean([g.ecount() for g in ensemble_min]) / (num_nodes * (num_nodes - 1) / 2)
    while density_min < target_density:
        shift_min -= 0.3
        print(f"density_min = {density_min:.6f}, target_density = {target_density:.6f}")
        print(f"Out of boundaries, new shift_min = {shift_min:.4f}")
        shifted_min = lagrange_multipliers + shift_min
        ensemble_min = generate_qexp_undirected_configuration_ensemble_fast(
            q, shifted_min, num_nodes, 100, initial_num_edges, progress_bar=progress_bar
        )
        density_min = np.mean([g.ecount() for g in ensemble_min]) / (num_nodes * (num_nodes - 1) / 2)

    shifted_max = lagrange_multipliers + shift_max
    ensemble_max = generate_qexp_undirected_configuration_ensemble_fast(
        q, shifted_max, num_nodes, 100, initial_num_edges, progress_bar=progress_bar
    )
    density_max = np.mean([g.ecount() for g in ensemble_max]) / (num_nodes * (num_nodes - 1) / 2)
    while density_max > target_density:
        print(f"density_max = {density_max:.6f}, target_density = {target_density:.6f}")
        print(f"Out of boundaries, new shift_max = {shift_max:.4f}")
        shift_max += 0.3
        shifted_max = lagrange_multipliers + shift_max
        ensemble_max = generate_qexp_undirected_configuration_ensemble_fast(
            q, shifted_max, num_nodes, 100, initial_num_edges, progress_bar=progress_bar
        )
        density_max = np.mean([g.ecount() for g in ensemble_max]) / (num_nodes * (num_nodes - 1) / 2)

    print(f"Initial bounds: shift_min={shift_min} (density={density_min:.6f}), shift_max={shift_max} (density={density_max:.6f})")

    if (density_min > target_density and density_max > target_density) or (
        density_min < target_density and density_max < target_density
    ):
        print("Warning: Target density may be outside of the search range")

    increasing = density_max > density_min

    for iteration in range(max_iterations):
        shift_current = (shift_min + shift_max) / 2

        shifted_multipliers = lagrange_multipliers + shift_current
        test_ensemble = generate_qexp_undirected_configuration_ensemble_fast(
            q, shifted_multipliers, num_nodes, num_samples, initial_num_edges,
            skip_first_samples=skip_first_samples, progress_bar=progress_bar,
        )
        avg_density_current = (
            np.mean([g.ecount() for g in test_ensemble]) / (num_nodes * (num_nodes - 1) / 2)
        )

        if abs(target_density - avg_density_current) < precision:
            print(f"Converged to shift={shift_current:.4f}, density={avg_density_current:.6f} after {iteration+1} iterations")
            return shift_current, True

        if (avg_density_current > target_density and increasing) or (
            avg_density_current < target_density and not increasing
        ):
            shift_max = shift_current
        else:
            shift_min = shift_current

        print(f"Iteration {iteration+1}: shift={shift_current:.4f}, density={avg_density_current:.6f}")

    print("Warning: Maximum iterations reached without convergence")
    return shift_current, False


def compute_or_load(avg_deg, r, thetas, num_nodes, num_samples, initial_edges, save_dir):
    """Load a cached ensemble or compute one via fit_qexp_shift_fast.

    Returns (ensemble, shift, clustering) or (None, None, None) if fitting fails.
    """
    ensemble, shift = load_ensemble(save_dir, avg_deg, r)

    if ensemble is None:
        density = avg_deg / (num_nodes - 1)
        shift, converged = fit_qexp_shift_fast(
            density, r, thetas, num_nodes,
            num_samples=num_samples,
            shift_min=1,
            shift_max=3.5,
            initial_num_edges=initial_edges,
            precision=1e-4,
            progress_bar=True,
        )
        if not converged:
            print(f"  r={r:+}: did not converge — skipped")
            return None, None, None

        q = 1 - r / (num_nodes * (num_nodes - 1) / 2)
        ensemble = generate_qexp_undirected_configuration_ensemble_fast(
            q, thetas + shift, num_nodes, num_samples, initial_edges
        )
        save_ensemble(save_dir, avg_deg, r, ensemble, shift)
        print(f"  r={r:+}: computed and saved (shift={shift:.6f})")
    else:
        print(f"  r={r:+}: loaded from cache (shift={shift:.6f})")

    clustering = mean_clustering_ensemble(ensemble)
    print(f"  r={r:+}: C = {clustering:.5f}")
    return ensemble, shift, clustering
