"""Policy and value network.

The state is embedded once; every option row is scored against that embedding
(a pointer-style head), so the same network handles any number of options.
"""
import torch
import torch.nn as nn

