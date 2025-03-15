import os

import numpy as np
import schnetpack as spk
import pandas as pd

from ase.io import read



def prepare_aimd_database(dataset):

    # define paths
    xyz_path = f"/Users/dario/MeLanin/data/AIMD/{dataset}/trajectory.xyz"
    energies_path = f"/Users/dario/MeLanin/data/AIMD/{dataset}/energies.dat"
    forces_path = f"/Users/dario/MeLanin/data/AIMD/{dataset}/forces.dat"

    # read coordinates
    all_mols = read(xyz_path, index=":")
    num_mols = len(all_mols)
    num_atoms = len(all_mols[0])

    # read energies
    all_energies = np.loadtxt(energies_path, skiprows=1, usecols=4, max_rows=num_mols)

    # read forces
    all_forces = [[]]
    i = 4
    with open(forces_path, "r") as forces_file:
        for j, line in enumerate(forces_file):
            if i <= j < i + num_atoms:
                line = line.split()
                fx = float(line[3])
                fy = float(line[4])
                fz = float(line[5])
                all_forces[-1].append([fx, fy, fz])
            elif j >= i + num_atoms:
                all_forces[-1] = np.array(all_forces[-1])
                #if len(all_forces) == num_mols:
                #    break
                #else:
                #    all_forces.append([])
                #    i = i + num_atoms + 5
                all_forces.append([])
                i = i + num_atoms + 5
    
    print(num_mols, len(all_forces), all_forces[-2])

    # add moleclues with properties to database
    atoms_list = []
    properties_list = []
    for i in range(num_mols):
        properties = {
            "energy": [all_energies[i]],
            "forces": all_forces[i]
        }
        atoms_list.append(all_mols[i])
        properties_list.append(properties)
    
    new_dataset = spk.data.ASEAtomsData.create(
        f"{os.getcwd()}/{dataset}.db",
        distance_unit="Ang",
        property_unit_dict={"energy": "a.u.", "forces": "a.u."}
    )
    new_dataset.add_systems(property_list=properties_list, atoms_list=atoms_list)



def prepare_qmpc9_database(num_train, num_valid):

    # define paths
    qm9_path = "/Users/dario/datasets/GWSet/QM9/QM9_original_files"
    pc9_path = "/Users/dario/datasets/GWSet/PC9/PC9_original_files"
    qm9_xyz_path = "/Users/dario/datasets/GWSet/QM9/QM9_xyz_files"
    pc9_xyz_path = "/Users/dario/datasets/GWSet/PC9/PC9_closed_shell_xyz_files"
    pc9_assignment_file = "/Users/dario/datasets/GWSet/PC9/assignment_PC9_files.txt"

    # load PC9 file assignments
    pc9_assignment = pd.read_csv(
        pc9_assignment_file,
        sep="\t",
        header=None,
        names=("original", "new")
    )

    # load QM9 and PC9 smiles
    qm9_smiles_csv = "/Users/dario/datasets/GWSet/QM9/QM9_smiles.csv"
    pc9_smiles_csv = "/Users/dario/datasets/GWSet/PC9/PC9_smiles.csv"

    df_qm9_smiles = pd.read_csv(qm9_smiles_csv, sep=" ")
    df_qm9_smiles["SET"] = "qm9"
    df_pc9_smiles = pd.read_csv(pc9_smiles_csv, sep=" ")
    df_pc9_smiles["SET"] = "pc9"

    # combine QM9 and PC9, remove duplicates
    df_qmpc9_smiles = pd.concat((df_qm9_smiles, df_pc9_smiles))
    df_qmpc9_smiles = df_qmpc9_smiles.drop_duplicates(subset="SMILES")

    # randomly select training and validation samples (splitting is done after start of training)
    n = len(df_qmpc9_smiles)
    ids = [i for i in range(n)]
    np.random.shuffle(ids)
    sample_ids = ids[:num_train+num_valid]
    
    # exttract XYZs and HOMO energies of selected samples
    atoms_list = []
    energies_list = []
    for i in sample_ids:
        mol_id = df_qmpc9_smiles.iloc[i]["MOL_IDX"]
        dataset = df_qmpc9_smiles.iloc[i]["SET"]
        if dataset == "qm9":
            file = (6 - len(str(i))) * "0" + str(i)
            file = os.path.join(qm9_path, f"dsgdb9nsd_{file}.xyz")
            xyz_path = qm9_xyz_path
        elif dataset == "pc9":
            file = pc9_assignment.loc[pc9_assignment["new"] == f"mol_{mol_id}.xyz", "original"].iloc[0]
            file = os.path.join(pc9_path, file)
            xyz_path = pc9_xyz_path
        xyz_file = os.path.join(xyz_path, f"mol_{mol_id}.xyz")
        atoms = read(xyz_file, format="xyz", index=0)
        with open(file, "r") as f:
            for i, line in enumerate(f):
                if i == 1:
                    e_homo = float(line.split()[7])
                    break
        energy = {"homo": [e_homo]}
        atoms_list.append(atoms)
        energies_list.append(energy)
    
    # write collected XYZs and HOMO energies to database
    new_dataset = spk.data.ASEAtomsData.create(
        f"{os.getcwd()}/QMPC9.db",
        distance_unit="Ang",
        property_unit_dict={"homo": "Ha"}
    )
    new_dataset.add_systems(property_list=energies_list, atoms_list=atoms_list)



prepare_aimd_database("monomer")
