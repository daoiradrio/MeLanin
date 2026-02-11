import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from melanin.models.physnet.layers.RBFLayer import *
from melanin.models.physnet.layers.NeuronLayer import *
from melanin.models.physnet.layers.DenseLayer import *
from melanin.models.physnet.layers.ResidualLayer import *

class InteractionLayer(nn.Module, NeuronLayer):
    def __str__(self):
        return "interaction_layer"+NeuronLayer.__str__(self)

    def __init__(self, K, F, num_residual, activation_fn=None, seed=None, scope=None, keep_prob=1.0, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, K, F, activation_fn)
        self._keep_prob = keep_prob
        
        #transforms radial basis functions to feature space
        self._k2f = DenseLayer(K, F, W_init=torch.zeros([K, F], dtype=dtype).numpy(), use_bias=False, seed=seed, scope=scope, dtype=dtype)
        #rearrange feature vectors for computing the "message"
        self._dense_i = DenseLayer(F, F, activation_fn, seed=seed, scope=scope, dtype=dtype) # central atoms
        self._dense_j = DenseLayer(F, F, activation_fn, seed=seed, scope=scope, dtype=dtype) # neighbouring atoms
        #for performing residual transformation on the "message"
        self._residual_layer = nn.ModuleList()
        for i in range(num_residual):
            self._residual_layer.append(ResidualLayer(F, F, activation_fn, seed=seed, scope=scope, keep_prob=keep_prob, dtype=dtype))
        #for performing the final update to the feature vectors
        self._dense = DenseLayer(F, F, seed=seed, scope=scope, dtype=dtype)
        self._u = nn.Parameter(torch.ones([F], dtype=dtype))

    @property
    def keep_prob(self):
        return self._keep_prob

    @property
    def k2f(self):
        return self._k2f

    @property
    def dense_i(self):
        return self._dense_i

    @property
    def dense_j(self):
        return self._dense_j

    @property
    def residual_layer(self):
        return self._residual_layer

    @property
    def dense(self):
        return self._dense

    @property
    def u(self):
        return self._u
    
    def forward(self, x, rbf, idx_i, idx_j):
        #pre-activation
        if self.activation_fn is not None: 
            xa = F.dropout(self.activation_fn(x), p=1.0-self.keep_prob, training=self.training)
        else:
            xa = F.dropout(x, p=1.0-self.keep_prob, training=self.training)
        #calculate feature mask from radial basis functions
        g = self.k2f(rbf)
        #calculate contribution of neighbors and central atom
        xi = self.dense_i(xa)
        
        # PyTorch equivalent of tf.segment_sum
        # tf.segment_sum(data, segment_ids) accumulates data[i] into output[segment_ids[i]]
        xj_neighbors = g * xa[idx_j]  # Gather neighbors and apply mask
        xj = torch.zeros_like(xi)
        xj.index_add_(0, idx_i, self.dense_j(xj_neighbors))
        
        #add contributions to get the "message" 
        m = xi + xj 
        for i in range(len(self.residual_layer)):
            m = self.residual_layer[i](m)
        if self.activation_fn is not None: 
            m = self.activation_fn(m)
        x = self.u*x + self.dense(m)
        return x
