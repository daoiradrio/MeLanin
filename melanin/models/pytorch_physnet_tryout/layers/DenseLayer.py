import torch
import torch.nn as nn
import numpy as np
from melanin.models.physnet.layers.NeuronLayer import *
from melanin.models.physnet.layers.util import *

class DenseLayer(nn.Module, NeuronLayer):
    def __str__(self):
        return "dense"+NeuronLayer.__str__(self)

    def __init__(self, n_in, n_out, activation_fn=None, W_init=None, b_init=None, use_bias=True, regularization=True, seed=None, scope=None, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, n_in, n_out, activation_fn)
        
        #define weight
        if W_init is None:
            W_init = semi_orthogonal_glorot_weights(n_in, n_out, seed=seed) 
        self._W  = nn.Parameter(torch.tensor(W_init, dtype=dtype))

        #define l2 loss term for regularization
        if regularization:
            self._regularization = True
        else:
            self._regularization = False

        #define bias
        self._use_bias = use_bias
        if self.use_bias:
            if b_init is None:
                b_init = torch.zeros([self.n_out], dtype=dtype)
            else:
                b_init = torch.tensor(b_init, dtype=dtype)
            self._b = nn.Parameter(b_init)

    @property
    def W(self):
        return self._W

    @property
    def b(self):
        return self._b

    @property
    def l2loss(self):
        if self._regularization:
            return torch.sum(self.W ** 2)
        else:
            return 0.0
    
    @property
    def use_bias(self):
        return self._use_bias

    def forward(self, x):
        y = torch.matmul(x, self.W)
        if self.use_bias:
            y += self.b
        if self.activation_fn is not None: 
            y = self.activation_fn(y)
        return y
