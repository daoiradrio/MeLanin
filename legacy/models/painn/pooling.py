import torch

from torch_geometric.nn import SetTransformerAggregation
from typing import Dict



class SetTransformerAtomwise(torch.nn.Module):

    def __init__(
        self,
        n_in: int,
        n_out: int=1,
        output_key: str="y",
        heads=1,
        num_encoder_blocks=1,
        num_decoder_blocks=1,
        concat=True,
        layer_norm=False,
        dropout=0
    ):
        super(SetTransformerAtomwise, self).__init__()

        self.n_out = n_out
        self.output_key = output_key
        self.model_outputs = [output_key]

        self.att_pool = SetTransformerAggregation(
            channels=n_in,
            heads=heads,
            num_encoder_blocks=num_encoder_blocks,
            num_decoder_blocks=num_decoder_blocks,
            concat=concat,
            layer_norm=layer_norm,
            dropout=dropout
        )
        self.feat_pool = torch.nn.Linear(in_features=n_in, out_features=n_out, bias=False)
    

    def forward(self, inputs: Dict[str, torch.Tensor]):
        idx_m = inputs["_idx_m"]
        maxm = int(idx_m[-1]) + 1
        y = self.att_pool(
            x=inputs["scalar_representation"],
            index=idx_m,
            dim=-2,
            dim_size=maxm
        )
        y = self.feat_pool(y)
        y = torch.squeeze(y, dim=-1)
        inputs[self.output_key] = y
        return inputs
