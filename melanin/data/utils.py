import os
import torch

import numpy as np
import schnetpack as spk

from ase.io import read



def prepare_aimd_database(dataset):

    # define paths
    xyz_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/trajectory.xyz")
    energies_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/energies.dat")
    forces_path = os.path.join(os.getenv("HOME"), f"MeLanin/assets/AIMD/{dataset}/forces.dat")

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
        os.path.join(os.getcwd(), f"{dataset}.db"),
        distance_unit="Ang",
        property_unit_dict={"energy": "a.u.", "forces": "a.u."}
    )
    new_dataset.add_systems(property_list=properties_list, atoms_list=atoms_list)



def calc_loss_weights_spk(dataset):
    """
    Calculate appropriate loss weights for energy and forces based on 
    their standard deviations in the training data.
    
    Returns weights that normalize the loss contributions.
    """
    # Energy statistics
    energy_count = 0
    energy_mean = 0#torch.tensor(0.0, dtype=torch.float64)
    energy_M2 = 0#torch.tensor(0.0, dtype=torch.float64)
    
    # Force component statistics
    force_count = 0
    force_mean = 0#torch.zeros(3, dtype=torch.float64)
    force_M2 = 0#torch.zeros(3, dtype=torch.float64)
    
    #for data in dataset:
    for i in range(len(dataset)):
        data = dataset[i]
        
        # Energy statistics
        energy = data["energy"] / data["_n_atoms"]  # Shape: [batch_size]
        energy_count += 1
        delta = energy - energy_mean
        energy_mean += delta / energy_count
        delta2 = energy - energy_mean
        energy_M2 += delta * delta2
        
        # Force statistics
        forces = data["forces"].flatten().double()
        
        new_count = force_count + forces.size(0)
        
        sample_mean = torch.mean(forces)  # Shape: [batch_size * n_atoms * 3]
        sample_m2 = torch.sum((forces - sample_mean)**2)
        
        delta = sample_mean - force_mean
        force_mean += delta * forces.size(0) / new_count
        corr = force_count * forces.size(0) / new_count
        force_M2 += sample_m2 + delta**2 * corr
        force_count = new_count
    
    # Calculate standard deviations
    energy_std = torch.sqrt(energy_M2 / energy_count)
    force_std = torch.sqrt(force_M2 / force_count)
    
    # Calculate weights (inverse of variance)
    # Standard practice: w = 1 / σ²
    energy_weight = 1.0 / (energy_std**2)
    force_weight = 1.0 / (force_std**2)
    
    # Normalize so they sum to 1 (optional, but common)
    total = energy_weight + force_weight
    energy_weight_normalized = energy_weight / total
    force_weight_normalized = force_weight / total
    
    '''
    print(f"Energy - Mean: {energy_mean:.6f}, Std: {energy_std:.6f}")
    print(f"Forces - Mean: {force_mean:.6f}, Std: {force_std:.6f}")
    print(f"\nRaw weights (1/σ²):")
    print(f"  Energy weight: {energy_weight:.6e}")
    print(f"  Force weight:  {force_weight:.6e}")
    print(f"\nNormalized weights (sum to 1):")
    print(f"  Energy weight: {energy_weight_normalized:.6f}")
    print(f"  Force weight:  {force_weight_normalized:.6f}")
    print(f"\nForce/Energy weight ratio: {force_weight_normalized/energy_weight_normalized:.2f}")
    '''
    '''
    return {
        'energy_weight': float(energy_weight_normalized),
        'force_weight': float(force_weight_normalized),
        'energy_std': float(energy_std),
        'force_std': float(force_std),
        'energy_mean': float(energy_mean),
        'force_mean': float(force_mean)
    }
    '''
    return float(energy_weight_normalized), float(force_weight_normalized)



def calc_loss_weights_visnet(dataset):
    energy_count = 0
    energy_mean = 0#torch.tensor(0.0, dtype=torch.float64)
    energy_M2 = 0#torch.tensor(0.0, dtype=torch.float64)
    
    # Force component statistics
    force_count = 0
    force_mean = 0#torch.zeros(3, dtype=torch.float64)
    force_M2 = 0#torch.zeros(3, dtype=torch.float64)
    
    #for data in dataset:
    for i in range(len(dataset)):
        N, _, _, energy, forces, _, _ = dataset[i]
        
        # Energy statistics
        energy = (energy / N).double()
        energy_count += 1
        delta = energy - energy_mean
        energy_mean += delta / energy_count
        delta2 = energy - energy_mean
        energy_M2 += delta * delta2
        
        # Force statistics
        forces = forces.flatten().double()
  
        new_count = force_count + forces.size(0)
        
        sample_mean = torch.mean(forces)  # Shape: [batch_size * n_atoms * 3]
        sample_m2 = torch.sum((forces - sample_mean)**2)
        
        delta = sample_mean - force_mean
        force_mean += delta * forces.size(0) / new_count
        corr = force_count * forces.size(0) / new_count
        force_M2 += sample_m2 + delta**2 * corr
        force_count = new_count
    
    # Calculate standard deviations
    energy_std = torch.sqrt(energy_M2 / energy_count)
    force_std = torch.sqrt(force_M2 / force_count)
    
    # Calculate weights (inverse of variance)
    # Standard practice: w = 1 / σ²
    energy_weight = 1.0 / (energy_std**2)
    force_weight = 1.0 / (force_std**2)
    
    # Normalize so they sum to 1 (optional, but common)
    total = energy_weight + force_weight
    energy_weight_normalized = energy_weight / total
    force_weight_normalized = force_weight / total
    
    return float(energy_weight_normalized), float(force_weight_normalized)



def calc_loss_weights_physnet(dataset):
    energy_count = 0
    energy_mean = 0#torch.tensor(0.0, dtype=torch.float64)
    energy_M2 = 0#torch.tensor(0.0, dtype=torch.float64)
    
    # Force component statistics
    force_count = 0
    force_mean = 0#torch.zeros(3, dtype=torch.float64)
    force_M2 = 0#torch.zeros(3, dtype=torch.float64)

    # Atomic charge component statistics
    atomic_charge_count = 0
    atomic_charge_mean = 0#torch.zeros(3, dtype=torch.float64)
    atomic_charge_M2 = 0#torch.zeros(3, dtype=torch.float64)
    
    #for data in dataset:
    for i in range(len(dataset)):
        N, _, _, energy, forces, _, atomic_charges = dataset[i]
        
        # Energy statistics
        energy = (energy / N).double()
        energy_count += 1
        delta = energy - energy_mean
        energy_mean += delta / energy_count
        delta2 = energy - energy_mean
        energy_M2 += delta * delta2
        
        # Force statistics
        forces = forces.flatten().double()
        
        new_count = force_count + forces.size(0)
        
        sample_mean = torch.mean(forces)
        sample_m2 = torch.sum((forces - sample_mean)**2)
        
        delta = sample_mean - force_mean
        force_mean += delta * forces.size(0) / new_count
        corr = force_count * forces.size(0) / new_count
        force_M2 += sample_m2 + delta**2 * corr
        force_count = new_count

        # Atomic charge statistics
        atomic_charges = atomic_charges.flatten().double()

        new_count = atomic_charge_count + atomic_charges.size(0)

        sample_mean = torch.mean(atomic_charges)
        sample_m2 = torch.sum((atomic_charges - sample_mean)**2)
        
        delta = sample_mean - atomic_charge_mean
        atomic_charge_mean += delta * atomic_charges.size(0) / new_count
        corr = atomic_charge_count * atomic_charges.size(0) / new_count
        atomic_charge_M2 += sample_m2 + delta**2 * corr
        atomic_charge_count = new_count
    
    # Calculate standard deviations
    energy_std = torch.sqrt(energy_M2 / energy_count)
    force_std = torch.sqrt(force_M2 / force_count)
    atomic_charge_std = torch.sqrt(atomic_charge_M2 / atomic_charge_count)
    
    # Calculate weights (inverse of variance)
    # Standard practice: w = 1 / σ²
    energy_weight = 1.0 / energy_std
    force_weight = 1.0 / force_std
    atomic_charge_weight = 1.0 / atomic_charge_std
    
    # Normalize so they sum to 1 (optional, but common)
    total = energy_weight + force_weight + atomic_charge_weight
    energy_weight_normalized = energy_weight / total
    force_weight_normalized = force_weight / total
    atomic_charge_weight_normalized = atomic_charge_weight / total
    
    return float(energy_weight_normalized), float(force_weight_normalized), float(atomic_charge_weight_normalized)
