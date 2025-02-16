import torch
import pandas as pd



class MelaninDimerSet(torch.utils.data.Dataset):

    def __init__(self, filepath: str):
        super().__init__()
        dimer_data = pd.read_csv(filepath, header=0, sep=" ")
        self.embedding = torch.Tensor(dimer_data.iloc[:,1:-2].values)
        self.G_rel = torch.Tensor(dimer_data.iloc[:,-2].values)
        self.E_exc = torch.Tensor(dimer_data.iloc[:,-1].values)

    
    def __len__(self):
        return self.embedding.shape[0]

    
    def __getitem__(self, i):
        return self.embedding[i,:], self.G_rel[i], self.E_exc[i]
    