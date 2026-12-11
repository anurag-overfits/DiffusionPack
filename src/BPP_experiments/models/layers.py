import torch 
import torch.nn as nn
import torch.functional as F
from einops.layers.torch import Rearrange #type: ignore
import einops #type: ignore
import math

class TimeStepEmbedding(nn.Module):
    def __init__(self,channels):
        super(TimeStepEmbedding,self).__init__()
        self.channels = channels

    def forward(self, time_steps: torch.Tensor, max_period: int = 1000) -> torch.Tensor:
        half = self.channels // 2
        frequencies = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=time_steps.device)
        args = time_steps[:, None].float() * frequencies[None]
        embeddings = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        return embeddings
