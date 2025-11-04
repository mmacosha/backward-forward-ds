import math

import torch
import torch.nn as nn

import src.utils as utils


def fourier_proj(time, embed_dim, max_dim=1e4):
    max_log_dim = math.log(max_dim) / (embed_dim // 2 - 1)
    embeddings = torch.arange(embed_dim // 2, device=time.device) * (- max_log_dim)
    embeddings = time[:, None] * torch.exp(embeddings)[None, :]
    return torch.cat([torch.sin(embeddings), torch.cos(embeddings)], dim=-1)


class Module(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.config = kwargs

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str):
        checkpoint = torch.load(checkpoint_path)
        model = cls(**checkpoint['config'])
        model.load_state_dict(checkpoint['state_dict'])
        return model
    
    def save(self, path: str):
        torch.save({
            'config': self.config,
            'state_dict': self.state_dict()
        }, path)


class Block(nn.Module):
    def __init__(self, in_dim, out_dim, use_ln: bool = False, 
                 skip_connection: bool = False):
        super().__init__()
        if in_dim != out_dim:
            assert not skip_connection, "Skip connection requires in_dim == out_dim"
        self.skip_connection = skip_connection
        self.block = nn.Sequential(
            nn.Linear(in_dim, out_dim), 
            nn.LayerNorm(out_dim) if use_ln else nn.Identity(), 
            nn.SiLU()
        )
    
    def forward(self, x):
        if self.skip_connection:
            return x + self.block(x)
        return self.block(x)


class SimpleNet(Module):
    def __init__(
            self, 
            x_emb_size: int, 
            in_dim: int = 2,
            out_dim: int = 2,
            t_emb_size: int = None,
            n_main_body_layers: int = 2,
            predict_log_var: bool = False,
            use_residual: bool = False
        ):
        super().__init__(
            x_emb_size=x_emb_size,
            in_dim=in_dim,
            t_emb_size=t_emb_size,
            n_main_body_layers=n_main_body_layers,
            predict_log_var=predict_log_var,
        )
        self.x_emb_size = x_emb_size
        self.t_emb_size = t_emb_size
        self.predict_log_var = predict_log_var

        self.x_embed = Block(
            in_dim, x_emb_size, 
            use_ln=True, 
            skip_connection=use_residual
        )
        
        combined_hidden_size = x_emb_size
        
        if self.t_emb_size is not None:
            self.t_embed = Block(
                t_emb_size, x_emb_size,
                use_ln=True,
                skip_connection=use_residual)
            combined_hidden_size += x_emb_size

        layers = []
        for i in range(n_main_body_layers):
            layers.append(
                Block(
                    combined_hidden_size if i == 0 else x_emb_size,
                    x_emb_size,
                    use_ln=True,
                    skip_connection=use_residual
                )
            )
        self.main_body = nn.Sequential(*layers)
        
        self.drift_head = nn.Linear(x_emb_size, out_dim)

        if self.predict_log_var:
            self.log_var_head = nn.Linear(x_emb_size, out_dim)

    def forward(self, x, t):
        if self.t_emb_size is None:
            x = torch.cat([x, t.view(-1, 1)], dim=1)

        embeddings = self.x_embed(x)

        if self.t_emb_size is not None:
            t_embed = fourier_proj(t, self.t_emb_size)
            t_embed = self.t_embed(t_embed)
            embeddings = torch.cat([embeddings, t_embed], dim=-1)
        
        embeddings = self.main_body(embeddings)
        drift = self.drift_head(embeddings)

        if self.predict_log_var:
            log_var = self.log_var_head(embeddings)
            return utils.ModelOutput(drift=drift, log_var=log_var)

        return utils.ModelOutput(drift=drift)
