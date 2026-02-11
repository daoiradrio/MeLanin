import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from melanin.models.physnet.layers.NeuronLayer import *
from melanin.models.physnet.layers.DenseLayer import *

class ResidualLayer(nn.Module, NeuronLayer):
    def __str__(self):
        return "residual_layer"+NeuronLayer.__str__(self)

    def __init__(self, n_in, n_out, activation_fn=None, W_init=None, b_init=None, use_bias=True, seed=None, scope=None, keep_prob=1.0, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, n_in, n_out, activation_fn)
        self._keep_prob = keep_prob
        
        self._dense    = DenseLayer(n_in,  n_out, activation_fn=activation_fn, 
            W_init=W_init, b_init=b_init, use_bias=use_bias, seed=seed, scope=scope, dtype=dtype)
        self._residual = DenseLayer(n_out, n_out, activation_fn=None, 
            W_init=W_init, b_init=b_init, use_bias=use_bias, seed=seed, scope=scope, dtype=dtype)
      
    @property
    def keep_prob(self):
        return self._keep_prob

    @property
    def dense(self):
        return self._dense

    @property
    def residual(self):
        return self._residual

    def forward(self, x):
        #pre-activation
        if self.activation_fn is not None: 
            y = F.dropout(self.activation_fn(x), p=1.0-self.keep_prob, training=self.training)
        else:
            y = F.dropout(x, p=1.0-self.keep_prob, training=self.training)
        x = x + self.residual(self.dense(y))
        return x
