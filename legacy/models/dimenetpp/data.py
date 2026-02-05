import os
import torch

import pandas as pd
#import pytorch_lightning as pl
import lightning as L

from ase import Atoms
#from ase.neighborlist import neighbor_list
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from random import shuffle
from tqdm import tqdm
from torch_geometric.datasets import QM9



class QM9DataModule(L.LightningDataModule):

    def __init__(self, num_train, num_valid, batch_size, d_cut):
        super().__init__()
        self.num_train = num_train
        self.num_valid = num_valid
        self.batch_size = batch_size
        self.d_cut = d_cut
    

    def prepare_data(self):
        pass
    

    def setup(self, stage):
        num_samples = self.num_train + self.num_valid
        mol_ids = [i for i in range(num_samples)]
        shuffle(mol_ids)
        qm9_data = QM9(root=os.path.join(os.getcwd(), "QM9"))
        self.data = qm9_data[mol_ids]


    def train_dataloader(self):
        return DataLoader(
            self.data[:self.num_train],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
        )
    

    def val_dataloader(self):
        return DataLoader(
            self.data[self.num_train : self.num_train + self.num_valid],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            persistent_workers=True
        )
        


class OE62DataModule(L.LightningDataModule):

    def __init__(self, num_train, num_valid, batch_size, d_cut):
        super().__init__()
        self.num_train = num_train
        self.num_valid = num_valid
        self.batch_size = batch_size
        self.d_cut = d_cut
    

    def prepare_data(self):
        pass
    

    def setup(self, stage):
        df = pd.read_json("/Users/dario/datasets/oe62/df_5k.json", orient="split")

        num_mols = len(df)
        mol_ids = [i for i in range(num_mols)]
        shuffle(mol_ids)

        self.samples = []
        for i in tqdm(mol_ids, leave=False):
            e_homo = torch.tensor([df.iloc[i]["energies_occ_gw_qzvp"][-1]], dtype=torch.float32)
            xyz = df.iloc[i]["xyz_pbe_relaxed"].split()
            num_atoms = int(xyz[0])
            elems = ""
            coords = []
            for j in range(num_atoms):
                elem, x, y, z = xyz[1+j*4 : 1+(j+1)*4]
                x = float(x)
                y = float(y)
                z = float(z)
                elems += elem
                coords.append((x, y, z))
            atoms = Atoms(symbols=elems, positions=coords)
            #idx_i, idx_j = neighbor_list(quantities="ij", a=atoms, cutoff=self.d_cut)
            #idx_i = torch.from_numpy(idx_i)
            #idx_j = torch.from_numpy(idx_j)
            #edge_idx = torch.vstack((idx_i, idx_j))
            sample = Data(
                x=torch.tensor(atoms.get_atomic_numbers()),
                pos=torch.tensor(atoms.get_positions(), dtype=torch.float32),
                y=e_homo,
                #edge_index=edge_idx,
            )
            self.samples.append(sample)
    

    def train_dataloader(self):
        return DataLoader(
            self.samples[:self.num_train],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
        )
    

    def val_dataloader(self):
        return DataLoader(
            self.samples[self.num_train : self.num_train + self.num_valid],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=4,
            persistent_workers=True
        )
