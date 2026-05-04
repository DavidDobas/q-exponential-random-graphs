import os
import pickle

import numpy as np


def load_ensemble(save_dir, avg_deg, r):
    """Load a cached ensemble and shift from disk.

    Returns (ensemble, shift) or (None, None) if no cache exists.
    Handles both the new dict format {"ensemble": ..., "shift": ...}
    and the legacy format where data is the ensemble directly.
    """
    path = os.path.join(save_dir, f"avgdeg_{avg_deg}", f"r_{r}.pkl")
    if not os.path.exists(path):
        return None, None
    with open(path, "rb") as f:
        data = pickle.load(f)
    if isinstance(data, dict):
        return data.get("ensemble"), data.get("shift")
    return data, None


def save_ensemble(save_dir, avg_deg, r, ensemble, shift=None):
    """Save an ensemble (and optionally its Lagrange shift) to disk."""
    path = os.path.join(save_dir, f"avgdeg_{avg_deg}", f"r_{r}.pkl")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"ensemble": ensemble, "shift": shift}, f)


def save_npz(save_dir, filename, **arrays):
    """Save named numpy arrays to a compressed .npz file."""
    path = os.path.join(save_dir, filename)
    os.makedirs(save_dir, exist_ok=True)
    np.savez_compressed(path, **arrays)


def load_npz(save_dir, filename):
    """Load a .npz file. Returns a dict of arrays, or None if the file doesn't exist."""
    path = os.path.join(save_dir, filename)
    if not os.path.exists(path):
        return None
    return dict(np.load(path))
