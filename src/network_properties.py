import numpy as np

def annd(graph, mode="all"):
    if mode=="all":
        new_graph = graph.as_undirected()
    else:
        new_graph = graph
    annd_array = np.zeros(len(new_graph.vs))
    for i in range(len(new_graph.vs)):
        vertex = new_graph.vs[i]
        neighbors = vertex.neighbors(mode=mode)
        annd_array[i] = np.nanmean([neighbor.degree(mode=mode, loops=False) for neighbor in neighbors if neighbor != vertex])
    return annd_array

def clustering_coeff(graph):
    result = graph.transitivity_local_undirected()
    return result

def average_property_over_degree(degrees, property_values, max_degree=None):
    if not max_degree:
        max_degree = np.max(degrees)
    averaged_values = np.zeros(max_degree + 1)
    degree_hist = np.zeros(max_degree + 1)
    for degree_seq, property_value_seq in zip(degrees, property_values):
        for degree, property_value in zip(degree_seq, property_value_seq):
            averaged_values[degree] += property_value
            degree_hist[degree] += 1
    averaged_values[degree_hist == 0] = np.nan
    averaged_values = averaged_values/degree_hist
    return averaged_values

def average_property_over_degree_graphwise(degrees, property_values, max_degree=None):
    """Graph-level averaging: compute per-degree mean within each graph first,
    then average those per-graph means equally across graphs."""
    if not max_degree:
        max_degree = np.max(degrees)
    sum_values = np.zeros(max_degree + 1)
    count_graphs = np.zeros(max_degree + 1)
    for degree_seq, property_value_seq in zip(degrees, property_values):
        degree_arr = np.array(degree_seq)
        property_arr = np.array(property_value_seq, dtype=float)
        for k in range(max_degree + 1):
            mask = degree_arr == k
            if mask.any():
                sum_values[k] += np.nanmean(property_arr[mask])
                count_graphs[k] += 1
    result = np.where(count_graphs > 0, sum_values / count_graphs, np.nan)
    return result

def mean_clustering_ensemble(ensemble):
    return np.nanmean([np.nanmean(clustering_coeff(g)) for g in ensemble])