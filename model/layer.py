import math

import torch
from torch import nn
from torch.nn.init import kaiming_uniform_


class ALinear(nn.Module):
    def __init__(self, input_dim=0, output_dim=0, hidden_dim=64):
        super(ALinear, self).__init__()

        self.query_default = nn.Parameter(torch.randn(output_dim, hidden_dim))
        self.key_default = nn.Parameter(torch.randn(input_dim, hidden_dim))

        self.query_embedder = nn.Sequential(
            nn.Linear(1, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.key_embedder = nn.Sequential(
            nn.Linear(1, hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )

        kaiming_uniform_(self.query_default, a=math.sqrt(5)) if output_dim != 0 else None
        kaiming_uniform_(self.key_default, a=math.sqrt(5)) if input_dim != 0 else None

    def forward(self, input_data, input_mask=None, input_index=None, output_index=None):
        query = self.query_default if output_index is None else self.query_embedder(output_index.unsqueeze(-1))
        key = self.key_default if input_index is None else self.key_embedder(input_index.unsqueeze(-1))
        value = input_data.unsqueeze(-1)

        atten = torch.matmul(query, key.transpose(-1, -2))
        if input_mask is not None:
            atten = atten.masked_fill(input_mask.unsqueeze(-2) == 0, -1e12)

        score = torch.softmax(atten, dim=-1)
        out = torch.matmul(score, value).squeeze(-1)

        return out
