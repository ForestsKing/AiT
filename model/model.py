import torch.nn
import torch.nn as nn
from einops import repeat, rearrange

from model.layer import ALinear


class AiT(nn.Module):
    def __init__(self, args):
        super(AiT, self).__init__()

        self.variable_num = args.variable_num
        self.hidden_dim = args.hidden_dim
        self.head_num = args.head_num
        self.layer_num = args.layer_num

        self.static_variable_embed = nn.Parameter(torch.randn(self.variable_num, self.hidden_dim))

        self.temporal_encoder = ALinear(output_dim=self.hidden_dim, hidden_dim=self.hidden_dim)

        self.projection = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim * 4),
            nn.ReLU(),
            nn.Linear(self.hidden_dim * 4, self.hidden_dim),
        )

        self.spatial_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=self.hidden_dim,
                nhead=self.head_num,
                dim_feedforward=self.hidden_dim * 4,
                batch_first=True,
            ),
            num_layers=self.layer_num,
        )

        self.predictor = ALinear(input_dim=self.hidden_dim, hidden_dim=self.hidden_dim)

    def forward(self, observed_time, observed_data, observed_mask, predicted_time):
        batch_size = observed_time.shape[0]

        observed_time = repeat(observed_time, "B L -> B L N", N=self.variable_num)
        predicted_time = repeat(predicted_time, "B L -> B L N", N=self.variable_num)

        observed_data = rearrange(observed_data, "B L N -> (B N) L")
        observed_mask = rearrange(observed_mask, "B L N -> (B N) L")
        observed_time = rearrange(observed_time, "B L N -> (B N) L")
        dynamic_variable_embed = self.temporal_encoder(
            input_data=observed_data,
            input_mask=observed_mask,
            input_index=observed_time
        )

        dynamic_variable_embed = rearrange(dynamic_variable_embed, "(B N) D -> B N D", N=self.variable_num)
        static_variable_embed = repeat(self.static_variable_embed, "N D -> B N D", B=batch_size)
        variable_embed = torch.concat([static_variable_embed, dynamic_variable_embed], dim=-1)
        variable_embed = self.projection(variable_embed)

        variable_embed = self.spatial_encoder(variable_embed)

        variable_embed = rearrange(variable_embed, "B N D -> (B N) D")
        predicted_time = rearrange(predicted_time, "B L N -> (B N) L")
        predicted_data = self.predictor(input_data=variable_embed, output_index=predicted_time)

        predicted_data = rearrange(predicted_data, "(B N) L -> B L N", N=self.variable_num)

        return predicted_data
