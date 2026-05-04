import igraph as ig
import numpy as np
from numba import jit
from tqdm import tqdm


# ---------------------------------------------------------------------------
# JIT primitives
# ---------------------------------------------------------------------------

@jit(nopython=True)
def _qexp_ratio(current_H: float, proposed_H: float, q: float) -> float:
    """Metropolis acceptance ratio under q-exponential statistics."""
    if q == 1.0:
        return np.exp(current_H - proposed_H)
    num = 1.0 - (q - 1.0) * proposed_H
    den = 1.0 - (q - 1.0) * current_H
    if num >= 0.0 and den >= 0.0:
        return (num / den) ** (1.0 / (q - 1.0))
    return 0.0


@jit(nopython=True)
def _er_step(adj_matrix, current_L: int, theta: float, q: float, steps: int) -> int:
    """Run `steps` in-place Metropolis steps for the undirected ER model.

    Tracks the edge count L incrementally (H = theta * L), so no matrix
    copies or full sums are needed per step.  Returns the updated L.
    """
    n = adj_matrix.shape[0]
    for _ in range(steps):
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        while i == j:
            j = np.random.randint(0, n)
        if i > j:
            i, j = j, i

        delta = 1 - 2 * int(adj_matrix[i, j])
        ratio = _qexp_ratio(theta * current_L, theta * (current_L + delta), q)

        if np.random.random() < ratio:
            adj_matrix[i, j] = 1 - adj_matrix[i, j]
            adj_matrix[j, i] = adj_matrix[i, j]
            current_L += delta
    return current_L


@jit(nopython=True)
def _config_step(adj_matrix, current_H: float, thetas, q: float, steps: int) -> float:
    """Run `steps` in-place Metropolis steps for the undirected configuration model.

    Tracks H = sum_i theta_i * k_i incrementally: flipping edge (i,j) shifts
    H by delta * (theta_i + theta_j).  Returns the updated H.
    """
    n = adj_matrix.shape[0]
    for _ in range(steps):
        i = np.random.randint(0, n)
        j = np.random.randint(0, n)
        while i == j:
            j = np.random.randint(0, n)
        if i > j:
            i, j = j, i

        delta = 1 - 2 * int(adj_matrix[i, j])
        proposed_H = current_H + delta * (thetas[i] + thetas[j])
        ratio = _qexp_ratio(current_H, proposed_H, q)

        if np.random.random() < ratio:
            adj_matrix[i, j] = 1 - adj_matrix[i, j]
            adj_matrix[j, i] = adj_matrix[i, j]
            current_H = proposed_H
    return current_H


@jit(nopython=True)
def _bfs_gcc_size(adj_matrix) -> int:
    """Size of the largest connected component via BFS (no igraph needed)."""
    n = adj_matrix.shape[0]
    visited = np.zeros(n, dtype=np.bool_)
    queue = np.empty(n, dtype=np.int64)
    max_size = 0
    for start in range(n):
        if visited[start]:
            continue
        queue[0] = start
        visited[start] = True
        head, tail = 0, 1
        while head < tail:
            node = queue[head]
            head += 1
            for neighbor in range(n):
                if adj_matrix[node, neighbor] and not visited[neighbor]:
                    visited[neighbor] = True
                    queue[tail] = neighbor
                    tail += 1
        if tail > max_size:
            max_size = tail
    return max_size


# Use the C++ ER step when available (faster PRNG) — same interface as _er_step
try:
    from ._mcmc_step import metropolis_er_undirected_step as _er_step  # noqa: F811
except ImportError:
    pass


# ---------------------------------------------------------------------------
# Sampler
# ---------------------------------------------------------------------------

def _init_adj(num_nodes: int, initial_num_edges: int) -> np.ndarray:
    upper_tri = np.array(np.triu_indices(num_nodes, k=1)).T
    n_init = min(initial_num_edges, len(upper_tri))
    chosen = upper_tri[np.random.choice(len(upper_tri), size=n_init, replace=False)]
    adj = np.zeros((num_nodes, num_nodes), dtype=np.int8)
    adj[chosen[:, 0], chosen[:, 1]] = 1
    adj |= adj.T
    return adj


class QExpSampler:
    """Metropolis-Hastings sampler for q-exponential random graph models.

    Parameters
    ----------
    q : float
        Entropic index.  q=1 recovers Boltzmann/Shannon statistics.
    lagrange_multipliers : array-like
        For ``model="er"``: a single-element list ``[theta]``.
        For ``model="configuration"``: a per-node array of thetas.
    model : {"er", "configuration"}
        Which graph model to sample.

    Examples
    --------
    >>> sampler = QExpSampler(q=0.999, lagrange_multipliers=[2.5], model="er")
    >>> graphs = sampler.sample(num_nodes=100, num_samples=500,
    ...                         initial_num_edges=50, skip_first_samples=20)
    """

    def __init__(self, q: float, lagrange_multipliers, model: str = "er"):
        self.q = q
        self.model = model
        if model == "er":
            self._theta = float(lagrange_multipliers[0])
        elif model == "configuration":
            self._thetas = np.asarray(lagrange_multipliers, dtype=np.float64)
        else:
            raise ValueError(f"Unknown model {model!r}. Choose 'er' or 'configuration'.")

    def _init_state(self, adj_matrix):
        if self.model == "er":
            return int(np.sum(adj_matrix)) // 2
        return float(np.dot(np.sum(adj_matrix, axis=1), self._thetas))

    def _advance(self, adj_matrix, state, n_steps: int):
        if self.model == "er":
            return _er_step(adj_matrix, state, self._theta, self.q, n_steps)
        return _config_step(adj_matrix, state, self._thetas, self.q, n_steps)

    def sample(
        self,
        num_nodes: int,
        num_samples: int,
        initial_num_edges: int,
        skip_first_samples: int = 0,
        steps_per_sample: int = None,
        progress_bar: bool = True,
    ) -> list:
        """Generate a list of igraph Graph objects from the stationary distribution.

        Parameters
        ----------
        num_nodes : int
        num_samples : int
            Number of graphs to return.
        initial_num_edges : int
            Number of edges in the random starting configuration.
        skip_first_samples : int
            Burn-in: number of steps_per_sample blocks to discard before collecting.
        steps_per_sample : int, optional
            MCMC steps between consecutive samples.  Defaults to ``num_nodes**2``.
        progress_bar : bool

        Returns
        -------
        list of igraph.Graph
        """
        if steps_per_sample is None:
            steps_per_sample = num_nodes ** 2

        adj = _init_adj(num_nodes, initial_num_edges)
        state = self._init_state(adj)

        for _ in tqdm(range(skip_first_samples), disable=not progress_bar, desc="burn-in"):
            state = self._advance(adj, state, steps_per_sample)

        graphs = []
        for _ in tqdm(range(num_samples), disable=not progress_bar):
            state = self._advance(adj, state, steps_per_sample)
            graphs.append(ig.Graph.Adjacency(adj, mode="undirected", loops=False))

        return graphs
