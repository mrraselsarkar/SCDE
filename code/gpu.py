"""Shared GPU setup for the SCDE revision experiments (gpu-compute rule).

Every entry script imports DEVICE from here. CUDA is required; there is no CPU
fallback.
"""
import os
import platform
import time

import numpy as np
import torch

if not torch.cuda.is_available():
    raise SystemExit("CUDA GPU required (gpu-compute rule); check the driver and the .venv torch build")
DEVICE = torch.device("cuda")
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.benchmark = True

T0 = time.time()


def seed_all(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def env_info():
    return {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "python": platform.python_version(),
        "wall_time_s": round(time.time() - T0, 1),
    }


def free():
    torch.cuda.empty_cache()


def t(x, dtype=torch.float32):
    """numpy -> GPU tensor."""
    return torch.as_tensor(np.asarray(x), dtype=dtype, device=DEVICE)


def n(x):
    """GPU tensor -> numpy."""
    return x.detach().cpu().numpy()
