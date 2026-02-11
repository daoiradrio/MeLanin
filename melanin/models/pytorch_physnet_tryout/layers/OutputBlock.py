import torch
import torch.nn as nn
from melanin.models.physnet.layers.NeuronLayer   import *
from melanin.models.physnet.layers.DenseLayer    import *
from melanin.models.physnet.layers.ResidualLayer import *

class OutputBlock(nn.Module, NeuronLayer):
    def __str__(self):
        return "output"+NeuronLayer.__str__(self)

    def __init__(self, F, num_residual, activation_fn=None, seed=None, scope=None, keep_prob=1.0, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, F, 2, activation_fn)
        
        self._residual_layer = nn.ModuleList()
        for i in range(num_residual):
            self._residual_layer.append(ResidualLayer(F, F, activation_fn, seed=seed, scope=scope, keep_prob=keep_prob, dtype=dtype))
        self._dense = DenseLayer(F, 2, W_init=torch.zeros([F, 2], dtype=dtype).numpy(), use_bias=False, scope=scope, dtype=dtype)
    
    @property
    def residual_layer(self):
        return self._residual_layer

    @property
    def dense(self):
        return self._dense

    def forward(self, x):
        for i in range(len(self.residual_layer)):
            x = self.residual_layer[i](x)
        if self.activation_fn is not None: 
            x = self.activation_fn(x)
        return self.dense(x)
