from collections import UserDict

import os
import random
import numpy as np
import torch

import matplotlib.pyplot as plt


def log_normal_density(x, mean, log_var):
    """Compute log dencity normal distribution."""
    batch_size = x.size(0)
    x = x.view(batch_size, -1)
    mean = mean.view(batch_size, -1)
    log_var = log_var.view(batch_size, -1)
    return - 0.5 * (log_var + torch.exp(- log_var) * (mean - x).pow(2)).sum(-1)


def seed_everything(seed: int = 42):
    # Python's built-in RNG
    random.seed(seed)

    # NumPy RNG
    np.random.seed(seed)

    # PyTorch RNGs
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)  # if using multi-GPU

    # Ensure deterministic behavior in cuDNN
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Force deterministic algorithms (will throw if unsupported ops are used)
    torch.use_deterministic_algorithms(True)

    # Environment variables for reproducibility
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"  # required for reproducibility with cuBLAS

    print(f"Seed set to {seed} (deterministic mode ON)")


class ModelOutput(UserDict):
    def __getattr__(self, name):
        return self.data[name]
    
    def contains(self, name) -> bool:
        return name in self.data
    
    def detach(self):
        for name, value in self.data.items():
            self.data[name] = value.detach()
    
    def cpu(self):
        for name, value in self.data.items():
            self.data[name] = value.cpu()
    
    def cuda(self, device=None):
        for name, value in self.data.items():
            self.data[name] = value.cuda(device)



def plot_trajectory(trajectory, timesteps, indices: list = None, 
                    title: str = None, limits=(-5, 5), color='b', size=0.5):
    if indices is not None:
        trajectory = [trajectory[i] for i in indices]
        timesteps = [timesteps[i] for i in indices]

    figure, axes  = plt.subplots(1, len(trajectory), figsize=(4 * len(trajectory), 4))
    if title is not None:
        figure.suptitle(title)
    
    for i, sample in enumerate(trajectory):
        if type(timesteps[i]) == str:
            title = f'{timesteps[i]}' 
        else:
            title = f'timestep: {round(timesteps[i], 4)}'
        
        axes[i].set_title(title)
        axes[i].scatter(sample[:, 0], sample[:, 1], c=color, s=size)
        axes[i].set_xlim(*limits)
        axes[i].set_ylim(*limits)
    
    return figure

