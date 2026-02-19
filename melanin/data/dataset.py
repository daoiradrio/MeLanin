import os
import torch
import random

import numpy as np

from torch.utils.data import Dataset
from ase.io import read
from tqdm import tqdm



random.seed(42)
np.random.seed(42)



class MelaninDataset(Dataset):

    def __init__(self, num_samples, N, Z, R, E, F, Q, Qa):
        super().__init__()
        self.num_samples = num_samples
        self.N = N
        self.Z = Z
        self.R = R
        self.E = E
        self.F = F
        self.Q = Q
        self.Qa = Qa
        

    def __len__(self):
        return self.num_samples


    def __getitem__(self, i):
        N_sample = self.N[i, :]
        Z_sample = self.Z[i, :]
        R_sample = self.R[i, :, :]
        E_sample = self.E[i, :]
        F_sample = self.F[i, :, :]
        Q_sample = self.Q[i, :]
        Qa_sample = self.Qa[i, :]
        return N_sample, Z_sample, R_sample, E_sample, F_sample, Q_sample, Qa_sample



class MelaninDatamodule(torch.nn.Module):

    def __init__(
        self,
        num_train,
        num_val,
        num_test,
        dataset,
        data_path,
    ):
        super().__init__()
        if not os.path.exists(data_path):
            self._prepare_data(data_path, dataset, num_train, num_val, num_test)
        self._read_data(data_path, num_train, num_val, num_test)


    def _read_data(self, data_path, num_train, num_val, num_test):
        train_path = os.path.join(data_path, "train")
        val_path = os.path.join(data_path, "val")
        test_path = os.path.join(data_path, "test")
        
        N_train = torch.load(os.path.join(train_path, "N.pt"), weights_only=True)
        Z_train = torch.load(os.path.join(train_path, "Z.pt"), weights_only=True)
        R_train = torch.load(os.path.join(train_path, "R.pt"), weights_only=True)
        E_train = torch.load(os.path.join(train_path, "E.pt"), weights_only=True)
        F_train = torch.load(os.path.join(train_path, "F.pt"), weights_only=True)
        Q_train = torch.load(os.path.join(train_path, "Q.pt"), weights_only=True)
        Qa_train = torch.load(os.path.join(train_path, "Qa.pt"), weights_only=True)

        N_val = torch.load(os.path.join(val_path, "N.pt"), weights_only=True)
        Z_val = torch.load(os.path.join(val_path, "Z.pt"), weights_only=True)
        R_val = torch.load(os.path.join(val_path, "R.pt"), weights_only=True)
        E_val = torch.load(os.path.join(val_path, "E.pt"), weights_only=True)
        F_val = torch.load(os.path.join(val_path, "F.pt"), weights_only=True)
        Q_val = torch.load(os.path.join(val_path, "Q.pt"), weights_only=True)
        Qa_val = torch.load(os.path.join(val_path, "Qa.pt"), weights_only=True)

        N_test = torch.load(os.path.join(test_path, "N.pt"), weights_only=True)
        Z_test = torch.load(os.path.join(test_path, "Z.pt"), weights_only=True)
        R_test = torch.load(os.path.join(test_path, "R.pt"), weights_only=True)
        E_test = torch.load(os.path.join(test_path, "E.pt"), weights_only=True)
        F_test = torch.load(os.path.join(test_path, "F.pt"), weights_only=True)
        Q_test = torch.load(os.path.join(test_path, "Q.pt"), weights_only=True)
        Qa_test = torch.load(os.path.join(test_path, "Qa.pt"), weights_only=True)

        self.train_dataset = MelaninDataset(num_train, N_train, Z_train, R_train, E_train, F_train, Q_train, Qa_train)
        self.val_dataset = MelaninDataset(num_val, N_val, Z_val, R_val, E_val, F_val, Q_val, Qa_val)
        self.test_dataset = MelaninDataset(num_test, N_test, Z_test, R_test, E_test, F_test, Q_test, Qa_test)


    def _prepare_data(self, data_path, dataset, num_train, num_val, num_test):
        # define paths
        xyz_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/trajectory.xyz")
        energies_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/energies.dat")
        forces_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/forces.dat")
        charges_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/charges.dat")

        # read coordinates
        all_mols = read(xyz_path, index=":")
        num_mols = len(all_mols)
        num_atoms = len(all_mols[0])

        # compute atomic reference energy baseline
        atomrefs = np.loadtxt(
            os.path.join(os.getenv("HOME"), "MeLanin/assets/single_atom_energies/atomrefs.dat"),
            usecols=(1,),
            dtype=np.float32
        )
        atomref_energy = 0
        for z in all_mols[0].get_atomic_numbers():
            atomref_energy += atomrefs[z]

        # read energies
        all_energies = np.loadtxt(energies_path, skiprows=1, usecols=4, max_rows=num_mols) - atomref_energy

        # read forces
        print("Preparing forces...")
        all_forces = [[]]
        i = 4
        with open(forces_path, "r") as forces_file:
            for j, line in tqdm(enumerate(forces_file), leave=False):
                if i <= j < i + num_atoms:
                    line = line.split()
                    fx = float(line[3])
                    fy = float(line[4])
                    fz = float(line[5])
                    all_forces[-1].append([fx, fy, fz])
                elif j >= i + num_atoms:
                    all_forces[-1] = np.array(all_forces[-1])
                    if len(all_forces) == num_mols:
                        break
                    else:
                        all_forces.append([])
                        i = i + num_atoms + 5
        print("Done.")
        
        # read charges and total charges
        print("Preparing charges and total charges...")
        all_total_charges = []
        all_charges = [[]]
        i = 5
        with open(charges_path, "r") as charges_file:
            for j, line in tqdm(enumerate(charges_file), leave=False):
                line = line.split()
                if len(line) == 0:
                    continue
                if i <= j < i + num_atoms:
                    charge = float(line[5])
                    all_charges[-1].append(charge)
                elif j >= i + num_atoms:
                    all_total_charges.append(float(line[7]))
                    all_charges[-1] = np.array(all_charges[-1])
                    if len(all_total_charges) == num_mols:
                        break
                    else:
                        all_charges.append([])
                        i = i + num_atoms + 8
        print("Done.")
        
        if num_train + num_val + num_test > num_mols:
            raise ValueError(
                f"Requested {num_train + num_val + num_test} samples "
                f"but only {num_mols} are available."
            )

        print("Writing to .pt files...")

        num_atoms_list = [len(mol) for mol in all_mols]

        N = torch.tensor(num_atoms_list, dtype=torch.long).reshape(-1, 1)
        Z = []
        R = []
        F = []
        Q = []
        Qa = []
        for mol, forces, charges, total_charge in zip(all_mols, all_forces, all_charges, all_total_charges):
            z = torch.tensor(mol.get_atomic_numbers(), dtype=torch.long)
            r = torch.tensor(mol.get_positions(), dtype=torch.float32)
            f = torch.tensor(forces, dtype=torch.float32)
            q = torch.tensor(total_charge, dtype=torch.float32)
            qa = torch.tensor(charges, dtype=torch.float32)
            Z.append(z)
            R.append(r)
            F.append(f)
            Q.append(q)
            Qa.append(qa)

        Z = torch.stack(Z, dim=0).to(dtype=torch.long)
        R = torch.stack(R, dim=0).to(dtype=torch.float32)
        E = torch.tensor(all_energies, dtype=torch.float32).reshape(-1, 1)
        F = torch.stack(F, dim=0).to(dtype=torch.float32)
        Q = torch.stack(Q, dim=0).to(dtype=torch.float32).reshape(-1, 1)
        Qa = torch.stack(Qa, dim=0).to(dtype=torch.float32)
        
        indices = np.random.permutation(num_mols)
        train_idx = indices[:num_train]
        val_idx = indices[num_train:num_train + num_val]
        test_idx = indices[num_train + num_val:num_train + num_val + num_test]

        os.makedirs(data_path, exist_ok=True)
        train_path = os.path.join(data_path, "train")
        val_path = os.path.join(data_path, "val")
        test_path = os.path.join(data_path, "test")
        os.makedirs(train_path, exist_ok=True)
        os.makedirs(val_path, exist_ok=True)
        os.makedirs(test_path, exist_ok=True)

        torch.save(N[train_idx], os.path.join(train_path, "N.pt"))
        torch.save(Z[train_idx], os.path.join(train_path, "Z.pt"))
        torch.save(R[train_idx], os.path.join(train_path, "R.pt"))
        torch.save(E[train_idx], os.path.join(train_path, "E.pt"))
        torch.save(F[train_idx], os.path.join(train_path, "F.pt"))
        torch.save(Q[train_idx], os.path.join(train_path, "Q.pt"))
        torch.save(Qa[train_idx], os.path.join(train_path, "Qa.pt"))

        torch.save(N[val_idx], os.path.join(val_path, "N.pt"))
        torch.save(Z[val_idx], os.path.join(val_path, "Z.pt"))
        torch.save(R[val_idx], os.path.join(val_path, "R.pt"))
        torch.save(E[val_idx], os.path.join(val_path, "E.pt"))
        torch.save(F[val_idx], os.path.join(val_path, "F.pt"))
        torch.save(Q[val_idx], os.path.join(val_path, "Q.pt"))
        torch.save(Qa[val_idx], os.path.join(val_path, "Qa.pt"))

        torch.save(N[test_idx], os.path.join(test_path, "N.pt"))
        torch.save(Z[test_idx], os.path.join(test_path, "Z.pt"))
        torch.save(R[test_idx], os.path.join(test_path, "R.pt"))
        torch.save(E[test_idx], os.path.join(test_path, "E.pt"))
        torch.save(F[test_idx], os.path.join(test_path, "F.pt"))
        torch.save(Q[test_idx], os.path.join(test_path, "Q.pt"))
        torch.save(Qa[test_idx], os.path.join(test_path, "Qa.pt"))

        print("Done.")


    def collate_fn(self, batch):
        curr_batch_size = len(batch)
        N, Z, R, E, F, Q, Qa = zip(*batch)
        N = torch.concatenate(N)
        Z = torch.concatenate(Z)
        R = torch.concatenate(R)
        E = torch.concatenate(E).reshape(-1, 1)
        F = torch.concatenate(F)
        Q = torch.concatenate(Q).reshape(-1, 1)
        Qa = torch.concatenate(Qa)
        B = torch.repeat_interleave(
            torch.arange(start=0, end=curr_batch_size, step=1),
            repeats=N
        )
        return {"z": Z, "pos": R, "batch": B}, N, E, F, Q, Qa
