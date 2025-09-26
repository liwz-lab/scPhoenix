import numpy as np
import torch
import torch.nn as nn
import scanpy as sc

def cosine_encoding_new(coords, dim=50, temperature=0.7, dtype=torch.float32):
    """
        Generate a sinusoidal positional encoding (cosine + sine) for 2D coordinates.

        Args:
            coords (array-like or torch.Tensor): Input 2D coordinates of shape [N, 2].
            dim (int): Target embedding dimension (default: 50).
            temperature (float): Scaling factor to control frequency distribution (default: 0.7).
            dtype (torch.dtype): Data type for computation (default: torch.float32).

        Returns:
            torch.Tensor: Encoded coordinates of shape [N, dim], values in [0, 1].
    """
    if not isinstance(coords, torch.Tensor):
        coords = torch.tensor(coords, dtype=dtype)

    max_vals, _ = torch.max(coords, dim=0)
    normalized_coords = coords / (max_vals + 1e-6)

    N = coords.shape[0]
    num_freqs = (dim+3) // 4

    log_freqs = torch.linspace(
        torch.log(torch.tensor(2 / N)) / temperature,
        torch.log(torch.tensor(2.0)) / temperature,
        steps=num_freqs
    )
    freqs = torch.exp(log_freqs)

    encodings = []
    for coord in [normalized_coords[:, 0], normalized_coords[:, 1]]:
        scaled_coord = coord.unsqueeze(-1) * freqs.unsqueeze(0)

        sin_components = (torch.sin(2 * np.pi * scaled_coord) + 1) / 2  # [N, num_freqs]
        cos_components = (torch.cos(2 * np.pi * scaled_coord) + 1) / 2  # [N, num_freqs]

        interleaved = torch.stack([sin_components, cos_components], -1).view(N, -1)
        encodings.append(interleaved)

    encoding = torch.cat(encodings, dim=-1)[:, :dim]

    return torch.clamp(encoding, 0.0, 1.0)






