"""Modal runtime images for development and final fits."""
import modal

CORES = 8
packages = ("numpy", "scipy", "polars>=1.30,<2", "scikit-learn>=1.8,<1.10",
            "matplotlib", "joblib", "tabulate")
base = modal.Image.debian_slim(python_version="3.12").pip_install(*packages)
cpu_image = (base.pip_install("xgboost").env({"LABS_N_JOBS": str(CORES),
             "POLARS_MAX_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"})
             .add_local_python_source("labs"))
gpu_image = (base.pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
             .add_local_python_source("labs"))
GPU = ["A100-40GB", "L40S", "A100-80GB", "H100"]
