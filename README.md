# q-Exponential Random Graphs

Reference implementation for **q-Exponential Random Graphs: higher-order networks from simple constraints** — enabling full reproduction of figures, experiments, and analytical results presented in the thesis.

The codebase covers:

- Metropolis–Hastings sampling under q-exponential statistics for directed and undirected networks
- Erdős–Rényi and configuration-model ensembles with q-exponential edge probabilities
- Saddle-point equation solvers and phase-transition detection
- Network observables (ANND, clustering, degree distribution, GCC size)
- An optional fast C++ inner loop via pybind11 (`src/_mcmc_step.cpp`)

---

## Requirements

- Python ≥ 3.10
- [uv](https://docs.astral.sh/uv/) (recommended) — or pip

---

## Installation

### With uv (recommended)

```bash
# Clone the repository
git clone <repo-url>
cd q-exponential-random-graphs

# Create a virtual environment and install all dependencies
uv sync
```

### With pip

```bash
git clone <repo-url>
cd q-exponential-random-graphs

python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install .
```

---

## Optional: C++ acceleration

The Metropolis inner loop has an optional pybind11 C++ extension that speeds up large simulations. To build it:

```bash
uv pip install pybind11
python src/setup_ext.py build_ext --inplace
```

If the extension is not built, the code falls back to the Numba-JIT implementation automatically.

---

## Running the notebook

```bash
# With uv
uv run jupyter notebook results.ipynb

# With pip (after activating the venv)
jupyter notebook results.ipynb
```

The notebook `results.ipynb` reproduces all figures and experiments from the thesis.

---

## Project layout

```
src/
├── general_model.py                  # Abstract base class for MCMC models
├── metropolis.py                     # Generic Metropolis–Hastings sampler
├── qexp.py                           # QExp model + fast JIT Metropolis steps
├── qexp_1dim.py                      # 1-dimensional (bitstring) q-exponential model
├── hamiltonians.py                   # Graph Hamiltonians (ER, configuration model)
├── ensemble_generators.py            # High-level ensemble generation functions
├── shannonian_models.py              # Shannon (q=1) reference ensembles
├── network_properties.py             # ANND, clustering, degree averaging
├── saddle_point_equation_solvers.py  # Fixed-point finders, phase-transition detection
└── _mcmc_step.cpp                    # Optional pybind11 C++ acceleration
results.ipynb                         # Reproduces all thesis figures
pyproject.toml                        # uv/pip project metadata
```
