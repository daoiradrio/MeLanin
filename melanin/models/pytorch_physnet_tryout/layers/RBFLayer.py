import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from melanin.models.physnet.layers.NeuronLayer import *
from melanin.models.physnet.layers.DenseLayer import *

#inverse softplus transformation
def softplus_inverse(x):
    return x + np.log(-np.expm1(-x))

#radial basis function expansion
class RBFLayer(nn.Module, NeuronLayer):
    def __str__(self):
        return "radial_basis_function_layer"+NeuronLayer.__str__(self)

    def __init__(self, K, cutoff, scope=None, dtype=torch.float32):
        nn.Module.__init__(self)
        NeuronLayer.__init__(self, 1, K, None)
        self._K = K
        self._cutoff = cutoff
        
        #initialize centers
        centers = softplus_inverse(np.linspace(1.0,np.exp(-cutoff),K))
        self._centers = nn.Parameter(F.softplus(torch.tensor(centers, dtype=dtype)))

        #initialize widths (inverse softplus transformation is applied, such that softplus can be used to guarantee positive values)
        widths = [softplus_inverse((0.5/((1.0-np.exp(-cutoff))/K))**2)]*K
        self._widths = nn.Parameter(F.softplus(torch.tensor(widths, dtype=dtype)))

    @property
    def K(self):
        return self._K

    @property
    def cutoff(self):
        return self._cutoff
    
    @property
    def centers(self):
        return F.softplus(self._centers)   

    @property
    def widths(self):
        return F.softplus(self._widths)  

    #cutoff function that ensures a smooth cutoff
    def cutoff_fn(self, D):
        x = D/self.cutoff
        x3 = x**3
        x4 = x3*x
        x5 = x4*x
        return torch.where(x < 1, 1 - 6*x5 + 15*x4 - 10*x3, torch.zeros_like(x))
    
    def forward(self, D):
        D = D.unsqueeze(-1) #necessary for proper broadcasting behaviour
        rbf = self.cutoff_fn(D)*torch.exp(-self.widths*(torch.exp(-D)-self.centers)**2)
        return rbf
