import torch
import torch.nn as nn
from melanin.models.physnet.layers.NeuronLayer      import *
from melanin.models.physnet.layers.InteractionLayer import *
from melanin.models.physnet.layers.ResidualLayer    import *

class InteractionBlock(nn.Module, NeuronLayer):
    def __str__(self):
        return "interaction_block"+NeuronLayer.__str__(self)

    def __init__(self, K, F, num_residual_atomic, num_residual_interaction, activation_fn=None, seed=None, scope=None, keep_prob=1.0, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, K, F, activation_fn)
        
        #interaction layer
        self._interaction = InteractionLayer(K, F, num_residual_interaction, activation_fn=activation_fn, seed=seed, scope=scope, keep_prob=keep_prob, dtype=dtype)

        #residual layers
        self._residual_layer = nn.ModuleList()
        for i in range(num_residual_atomic):
            self._residual_layer.append(ResidualLayer(F, F, activation_fn, seed=seed, scope=scope, keep_prob=keep_prob, dtype=dtype))

    @property
    def interaction(self):
        return self._interaction
    
    @property
    def residual_layer(self):
        return self._residual_layer

    def forward(self, x, rbf, idx_i, idx_j):
        x = self.interaction(x, rbf, idx_i, idx_j)
        for i in range(len(self.residual_layer)):
            x = self.residual_layer[i](x)
        return x
