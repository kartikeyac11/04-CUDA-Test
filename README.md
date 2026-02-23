# 04 - CUDA Test

## Overview
A minimal diagnostic script to **verify GPU availability** in the PyTorch environment. Used to confirm that CUDA is properly configured before running GPU-accelerated portfolio optimization and tensor network computations.

## Files
| File | Description |
|------|-------------|
| `letsee.py` | CUDA availability check script |

## Code Summary
```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0))
```

Prints whether CUDA is available and the name of the detected GPU device.

## Purpose
Many of the computations in this research project (e.g., Monte Carlo portfolio simulations, TTN variational optimization, entropic HRP) are GPU-accelerated using PyTorch. This script ensures the CUDA environment is correctly set up before running those workloads.

## Dependencies
- `torch` (PyTorch with CUDA support)

## Usage
```bash
python letsee.py
```

Expected output (if GPU is present):
```
True
NVIDIA GeForce RTX XXXX
```
