from .mcmc import QExpSampler


def generate_qexp_ensemble_undirected_fast(
    q,
    lagrange_multipliers,
    num_nodes,
    num_samples,
    initial_num_edges,
    skip_first_samples=0,
    steps_between_samples=None,
    progress_bar=True,
):
    """Sample an undirected Erdős-Rényi q-exponential ensemble.

    Parameters
    ----------
    q : float
        Entropic index (q=1 → Shannon/Boltzmann).
    lagrange_multipliers : list
        Single-element list ``[theta]``.
    num_nodes, num_samples, initial_num_edges : int
    skip_first_samples : int
        Burn-in blocks to discard.
    steps_between_samples : int, optional
        MCMC steps per sample.  Defaults to ``num_nodes**2``.
    progress_bar : bool

    Returns
    -------
    list of igraph.Graph
    """
    return QExpSampler(q, lagrange_multipliers, model="er").sample(
        num_nodes=num_nodes,
        num_samples=num_samples,
        initial_num_edges=initial_num_edges,
        skip_first_samples=skip_first_samples,
        steps_per_sample=steps_between_samples,
        progress_bar=progress_bar,
    )


def generate_qexp_undirected_configuration_ensemble_fast(
    q,
    lagrange_multipliers,
    num_nodes,
    num_samples,
    initial_num_edges,
    skip_first_samples=0,
    steps_between_samples=None,
    progress_bar=True,
):
    """Sample an undirected configuration-model q-exponential ensemble.

    Parameters
    ----------
    q : float
        Entropic index.
    lagrange_multipliers : array-like
        Per-node theta array of length ``num_nodes``.
    num_nodes, num_samples, initial_num_edges : int
    skip_first_samples : int
        Burn-in blocks to discard.
    steps_between_samples : int, optional
        MCMC steps per sample.  Defaults to ``num_nodes**2``.
    progress_bar : bool

    Returns
    -------
    list of igraph.Graph
    """
    return QExpSampler(q, lagrange_multipliers, model="configuration").sample(
        num_nodes=num_nodes,
        num_samples=num_samples,
        initial_num_edges=initial_num_edges,
        skip_first_samples=skip_first_samples,
        steps_per_sample=steps_between_samples,
        progress_bar=progress_bar,
    )
