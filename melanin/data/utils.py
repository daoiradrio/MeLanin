import os

import numpy as np
import schnetpack as spk

from ase.io import read



def prepare_aimd_database(dataset):

    # define paths
    xyz_path = f"/Users/dario/MeLanin/assets/AIMD/{dataset}/trajectory.xyz"
    energies_path = f"/Users/dario/MeLanin/assets/AIMD/{dataset}/energies.dat"
    forces_path = f"/Users/dario/MeLanin/assets/AIMD/{dataset}/forces.dat"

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
                if len(all_forces) == num_mols:
                    break
                else:
                    all_forces.append([])
                    i = i + num_atoms + 5
                #all_forces.append([])
                #i = i + num_atoms + 5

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



if __name__ == "__main__":
    prepare_aimd_database("monomer")
