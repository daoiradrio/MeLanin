from typing import Dict, Optional

import torch
import torch.nn as nn

import schnetpack.properties as properties


class PairwiseDistances(nn.Module):
    """
    Compute pair-wise distances from indices provided by a neighbor list transform.
    """

    def forward(self, inputs: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        R = inputs[properties.R]
        offsets = inputs[properties.offsets]
        idx_i = inputs[properties.idx_i]
        idx_j = inputs[properties.idx_j]

        # To avoid error in Windows OS
        idx_i = idx_i.long()
        idx_j = idx_j.long()

        Rij = R[idx_j] - R[idx_i] + offsets
        inputs[properties.Rij] = Rij
        return inputs
