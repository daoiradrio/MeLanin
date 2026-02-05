import os
import torch

from torch_geometric.datasets import QM9
from torch.utils.data import Dataset
from random import shuffle



def collate(batch):
    curr_batch_size = len(batch)
    N, Z, R, alpha = zip(*batch)
    N = torch.concatenate(N)
    Z = torch.concatenate(Z)
    R = torch.concatenate(R)
    alpha = torch.concatenate(alpha)
    B = torch.repeat_interleave(
        torch.arange(start=0, end=curr_batch_size, step=1),
        repeats=N
    )
    return Z, R, B, alpha



class QM9Dataset(Dataset):

    def __init__(self, num_samples, data):
        super().__init__()
        self.num_samples = num_samples
        self.data = data
    

    def __len__(self):
        return self.num_samples
    

    def __getitem__(self, i):
        N = torch.tensor([self.data[i].z.size(0)])
        Z = self.data[i].z
        R = self.data[i].pos
        alpha = torch.tensor(self.data[i].y[0, 1]).view(-1, 1)
        return N, Z, R, alpha



class QM9DataModule:

    def __init__(self, num_train, num_val):
        super().__init__()
        self.num_train = num_train
        self.num_val = num_val

        mol_ids = [i for i in range(130831)]
        shuffle(mol_ids)
        train_ids = mol_ids[:num_train]
        val_ids = mol_ids[num_train : num_train+num_val]

        qm9_data = QM9(root=os.path.join(os.getcwd(), "QM9"))
        train_data = qm9_data[train_ids]
        val_data = qm9_data[val_ids]

        self.train_dataset = QM9Dataset(num_train, train_data)
        self.val_dataset = QM9Dataset(num_val, val_data)



data = QM9DataModule(num_train=120000, num_val=12000)

all_alphas = []
for i in range(120000):
    N, Z, R, alpha = data.train_dataset[i]
    all_alphas.append(alpha)
all_alphas = torch.tensor(all_alphas)

print(torch.mean(all_alphas), torch.std(all_alphas), torch.max(all_alphas), torch.min(all_alphas))
