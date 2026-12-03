"""Modal runtime images for development and final fits.

Both images install the pinned dependencies from pyproject.toml, so Modal and
the local .venv run the same versions. Torch runs only on Modal, so its pin
lives here, built for CUDA.
"""
from pathlib import Path

import modal

CORES = 8
PYTHON = "3.14"
TORCH = "torch==2.15.0"
TORCH_INDEX = "https://download.pytorch.org/whl/cu132"
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"

base = modal.Image.debian_slim(python_version=PYTHON).pip_install_from_pyproject(str(PYPROJECT))
cpu_image = (base.env({"LABS_N_JOBS": str(CORES),
             "POLARS_MAX_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
             .add_local_python_source("labs"))
gpu_image = (base.pip_install(TORCH, index_url=TORCH_INDEX)
             .add_local_python_source("labs"))
GPU = ["A100-40GB", "L40S", "A100-80GB", "H100"]
