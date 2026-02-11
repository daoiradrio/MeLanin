import torch
import numpy as np

#google's swish function
def swish(x):
    return x*torch.sigmoid(x)

#First time softplus was used as activation function: "Incorporating Second-Order Functional Knowledge for Better Option Pricing"
#(https://papers.nips.cc/paper/1920-incorporating-second-order-functional-knowledge-for-better-option-pricing.pdf)
def _softplus(x):
    return torch.log1p(torch.exp(x))

def softplus(x):
    #this definition is for numerical stability for x larger than 15 (single precision) 
    #or x larger than 34 (double precision), there is no numerical difference anymore 
    #between the softplus and a linear function
    return torch.where(x < 15.0, _softplus(torch.where(x < 15.0, x, torch.zeros_like(x))), x) 

def shifted_softplus(x):
    #return softplus(x) - np.log(2.0)
    return torch.nn.functional.softplus(x) - torch.log(torch.tensor(2.0))

#this ensures that the function is close to linear near the origin!
def scaled_shifted_softplus(x):
    return 2*shifted_softplus(x)

#is not really self-normalizing sadly...
def self_normalizing_shifted_softplus(x):
    return 1.875596256135042*shifted_softplus(x)

#general: log((exp(alpha)-1)*exp(x)+1)-alpha
def smooth_ELU(x):
    return torch.log1p(1.718281828459045*torch.exp(x))-1.0 #(e-1) = 1.718281828459045

def self_normalizing_smooth_ELU(x):
    return 1.574030675714671*smooth_ELU(x)

def self_normalizing_asinh(x): 
    return 1.256734802399369*torch.asinh(x)

def self_normalizing_tanh(x): 
    return 1.592537419722831*torch.tanh(x)
