"""Verify the HELIOS AI Python environment and basic CPU tensor operations."""

from __future__ import annotations

import shutil
import sys

import matplotlib
import numpy as np
import pandas as pd
import pytest
import torch
import tqdm


def main() -> int:
    print("HELIOS AI environment check")
    print(f"Python: {sys.version.split()[0]}")
    print(f"Interpreter: {sys.executable}")

    if sys.version_info[:2] != (3, 12):
        print("ERROR: This project setup expects Python 3.12.")
        return 1

    packages = {
        "NumPy": np.__version__,
        "Pandas": pd.__version__,
        "Matplotlib": matplotlib.__version__,
        "tqdm": tqdm.__version__,
        "pytest": pytest.__version__,
        "PyTorch": torch.__version__,
    }
    for name, version in packages.items():
        print(f"{name}: {version}")

    left = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    right = torch.ones((3, 2), dtype=torch.float32)
    result = left @ right
    torch.testing.assert_close(
        result,
        torch.tensor([[3.0, 3.0], [12.0, 12.0]]),
    )
    print(f"CPU tensor operation: passed (result shape {tuple(result.shape)})")

    if torch.cuda.is_available():
        print(f"CUDA: available ({torch.cuda.get_device_name(0)})")
    else:
        print("CUDA: not available; CPU training is ready.")

    for command in ("git", "code"):
        location = shutil.which(command)
        status = location if location else "not found on PATH"
        print(f"{command}: {status}")

    print("Environment check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
