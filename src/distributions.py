import math

import torch
import torch.distributions as distributions


class Zeros:
    def sample(self, num_samples):
        return torch.zeros(num_samples, 2)


class GMM:
    def __init__(self, r: int = 1, n_modes: int = 8, noise=0.01, device: str = 'cpu'):
        angles = torch.linspace(0, 2 * math.pi, n_modes + 1)[:-1]
        cos, sin = torch.cos(angles) * r, torch.sin(angles) * r
        
        means = torch.stack([cos, sin], dim=1).to(device)
        stds = torch.ones_like(means) * noise
        mode_probs = torch.ones(n_modes, device=device) / n_modes
        
        mix = distributions.Categorical(mode_probs)
        comp = distributions.Independent(
            base_distribution = distributions.Normal(means, stds),
            reinterpreted_batch_ndims=1
        )
        self.gmm = distributions.MixtureSameFamily(mix, comp)
        self.reward = None

    def sample(self, size):
        return self.gmm.sample((size, ))
    
    def log_density(self, x, *args, **kwargs):
        return self.gmm.log_prob(x)

    def get_mean_log_reward(self, x):
        return self.log_density(x).mean()


class Gaussian:
    def __init__(self, mean=0.0, std=1.0, dim=2, device='cpu'):
        self.dim = dim
        self.mean = torch.as_tensor(mean, device=device)
        self.sigma = torch.as_tensor(std, device=device)
        self.dist = distributions.Normal(self.mean, self.sigma)
        self.reward = None

    def sample(self, size: int):
        shape = (size, *self.dim) if isinstance(self.dim, tuple) else (size, self.dim)
        return self.dist.sample(shape)

    def log_density(self, x):
        log_density = self.dist.log_prob(x)
        log_density = log_density.view(log_density.size(0), -1).sum(dim=1)
        return log_density

    def get_mean_log_reward(self, x):
        return self.log_density(x).mean()
