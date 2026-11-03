import os

import numpy as np

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover
    torch = None

try:
    import schnetpack as spk
except ModuleNotFoundError:  # pragma: no cover
    spk = None

from ase.io import read



def prepare_test_database(
    dataset,
    mix_min_root=None,
    shuffle=True,
    seed=42,
):
    if spk is None:
        raise ModuleNotFoundError(
            "schnetpack is required to create an ASEAtomsData database. "
            "Install it (and its dependencies) to use prepare_mix_min_database."
        )

    if mix_min_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        mix_min_root = os.path.join(repo_root, "assets", "MIX_MIN")

    atoms_list = []
    properties_list = []

    data_root = os.path.join(mix_min_root, dataset)
    energies_dir = os.path.join(data_root, "energies")
    forces_dir = os.path.join(data_root, "forces")
    strucs_dir = os.path.join(data_root, "strucs")

    if not os.path.isdir(energies_dir):
        raise FileNotFoundError(f"Missing energies directory: {energies_dir}")
    if not os.path.isdir(forces_dir):
        raise FileNotFoundError(f"Missing forces directory: {forces_dir}")
    if not os.path.isdir(strucs_dir):
        raise FileNotFoundError(f"Missing strucs directory: {strucs_dir}")

    energy_files = sorted(
        f for f in os.listdir(energies_dir) if f.endswith(".dat") and not f.startswith(".")
    )
    for energy_file in energy_files:
        sample_name = os.path.splitext(energy_file)[0]
        energy_path = os.path.join(energies_dir, energy_file)
        forces_path = os.path.join(forces_dir, f"{sample_name}.dat")
        struc_path = os.path.join(strucs_dir, f"{sample_name}.xyz")

        if not os.path.exists(forces_path):
            raise FileNotFoundError(
                f"Missing forces file for sample '{sample_name}': {forces_path}"
            )
        if not os.path.exists(struc_path):
            raise FileNotFoundError(
                f"Missing structure file for sample '{sample_name}': {struc_path}"
            )

        atoms = read(struc_path)
        num_atoms = len(atoms)

        energy = float(np.loadtxt(energy_path))

        forces_arr = np.loadtxt(forces_path)
        if forces_arr.ndim == 1:
            if forces_arr.size != 3 * num_atoms:
                raise ValueError(
                    f"Unexpected forces length for '{sample_name}': "
                    f"got {forces_arr.size}, expected {3 * num_atoms}."
                )
            forces = forces_arr.reshape(num_atoms, 3)
        else:
            if forces_arr.shape != (num_atoms, 3):
                raise ValueError(
                    f"Unexpected forces shape for '{sample_name}': "
                    f"got {forces_arr.shape}, expected ({num_atoms}, 3)."
                )
            forces = forces_arr

        atoms_list.append(atoms)
        properties_list.append({"energy": [energy], "forces": forces})

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(atoms_list))
        atoms_list = [atoms_list[i] for i in perm]
        properties_list = [properties_list[i] for i in perm]

    db_path = f"{dataset}.db"
    if not os.path.isabs(db_path):
        db_path = os.path.join(os.getcwd(), db_path)

    new_dataset = spk.data.ASEAtomsData.create(
        db_path,
        distance_unit="Ang",
        property_unit_dict={"energy": "a.u.", "forces": "a.u."},
    )
    new_dataset.add_systems(property_list=properties_list, atoms_list=atoms_list)



def prepare_mix_tetramer_database(
    output_db_path="mix_tetramer",
    mix_min_root=None,
    shuffle=True,
    seed=42,
):
    if spk is None:
        raise ModuleNotFoundError(
            "schnetpack is required to create an ASEAtomsData database. "
            "Install it (and its dependencies) to use prepare_mix_min_database."
        )

    if mix_min_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        mix_min_root = os.path.join(repo_root, "assets", "MIX_MIN")

    atoms_list = []
    properties_list = []

    for dir_idx in [1, 2, 3, 4, 5]:
        tetramer_root = os.path.join(mix_min_root, f"tetramer{dir_idx}")
        energies_dir = os.path.join(tetramer_root, "energies")
        forces_dir = os.path.join(tetramer_root, "forces")
        strucs_dir = os.path.join(tetramer_root, "strucs")

        if not os.path.isdir(energies_dir):
            raise FileNotFoundError(f"Missing energies directory: {energies_dir}")
        if not os.path.isdir(forces_dir):
            raise FileNotFoundError(f"Missing forces directory: {forces_dir}")
        if not os.path.isdir(strucs_dir):
            raise FileNotFoundError(f"Missing strucs directory: {strucs_dir}")

        energy_files = sorted(
            f for f in os.listdir(energies_dir) if f.endswith(".dat") and not f.startswith(".")
        )
        for energy_file in energy_files:
            sample_name = os.path.splitext(energy_file)[0]
            energy_path = os.path.join(energies_dir, energy_file)
            forces_path = os.path.join(forces_dir, f"{sample_name}.dat")
            struc_path = os.path.join(strucs_dir, f"{sample_name}.xyz")

            if not os.path.exists(forces_path):
                raise FileNotFoundError(
                    f"Missing forces file for sample '{sample_name}': {forces_path}"
                )
            if not os.path.exists(struc_path):
                raise FileNotFoundError(
                    f"Missing structure file for sample '{sample_name}': {struc_path}"
                )

            atoms = read(struc_path)
            num_atoms = len(atoms)

            energy = float(np.loadtxt(energy_path))

            forces_arr = np.loadtxt(forces_path)
            if forces_arr.ndim == 1:
                if forces_arr.size != 3 * num_atoms:
                    raise ValueError(
                        f"Unexpected forces length for '{sample_name}' (tetramer{dir_idx}): "
                        f"got {forces_arr.size}, expected {3 * num_atoms}."
                    )
                forces = forces_arr.reshape(num_atoms, 3)
            else:
                if forces_arr.shape != (num_atoms, 3):
                    raise ValueError(
                        f"Unexpected forces shape for '{sample_name}' (tetramer{dir_idx}): "
                        f"got {forces_arr.shape}, expected ({num_atoms}, 3)."
                    )
                forces = forces_arr

            atoms_list.append(atoms)
            properties_list.append({"energy": [energy], "forces": forces})

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(atoms_list))
        atoms_list = [atoms_list[i] for i in perm]
        properties_list = [properties_list[i] for i in perm]

    db_path = f"{output_db_path}.db"
    if not os.path.isabs(db_path):
        db_path = os.path.join(os.getcwd(), db_path)

    new_dataset = spk.data.ASEAtomsData.create(
        db_path,
        distance_unit="Ang",
        property_unit_dict={"energy": "a.u.", "forces": "a.u."},
    )
    new_dataset.add_systems(property_list=properties_list, atoms_list=atoms_list)



def prepare_mix_database(
    output_db_path="mix",
    mix_min_root=None,
    oligomers=("dimer", "trimer", "tetramer1"),
    shuffle=True,
    seed=42,
):
    """
    Create an ASEAtomsData database from assets/MIX_MIN.

    Expected layout (per oligomer):
      - <oligomer>/energies/<sample>.dat   (single float)
      - <oligomer>/forces/<sample>.dat    (3*N floats, one per line, or Nx3)
      - <oligomer>/strucs/<sample>.xyz    (single structure)

    The sample name (<sample>) must match across energies/forces/strucs. The
    resulting list of (structure, energy, forces) triples can be shuffled
    before writing to the database.
    """

    if spk is None:
        raise ModuleNotFoundError(
            "schnetpack is required to create an ASEAtomsData database. "
            "Install it (and its dependencies) to use prepare_mix_min_database."
        )

    if mix_min_root is None:
        repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        mix_min_root = os.path.join(repo_root, "assets", "MIX_MIN")

    atoms_list = []
    properties_list = []

    for oligomer in oligomers:
        oligomer_root = os.path.join(mix_min_root, oligomer)
        energies_dir = os.path.join(oligomer_root, "energies")
        forces_dir = os.path.join(oligomer_root, "forces")
        strucs_dir = os.path.join(oligomer_root, "strucs")

        if not os.path.isdir(energies_dir):
            raise FileNotFoundError(f"Missing energies directory: {energies_dir}")
        if not os.path.isdir(forces_dir):
            raise FileNotFoundError(f"Missing forces directory: {forces_dir}")
        if not os.path.isdir(strucs_dir):
            raise FileNotFoundError(f"Missing strucs directory: {strucs_dir}")

        energy_files = sorted(
            f for f in os.listdir(energies_dir) if f.endswith(".dat") and not f.startswith(".")
        )
        for energy_file in energy_files:
            sample_name = os.path.splitext(energy_file)[0]
            energy_path = os.path.join(energies_dir, energy_file)
            forces_path = os.path.join(forces_dir, f"{sample_name}.dat")
            struc_path = os.path.join(strucs_dir, f"{sample_name}.xyz")

            if not os.path.exists(forces_path):
                raise FileNotFoundError(
                    f"Missing forces file for sample '{sample_name}': {forces_path}"
                )
            if not os.path.exists(struc_path):
                raise FileNotFoundError(
                    f"Missing structure file for sample '{sample_name}': {struc_path}"
                )

            atoms = read(struc_path)
            num_atoms = len(atoms)

            energy = float(np.loadtxt(energy_path))

            forces_arr = np.loadtxt(forces_path)
            if forces_arr.ndim == 1:
                if forces_arr.size != 3 * num_atoms:
                    raise ValueError(
                        f"Unexpected forces length for '{sample_name}' ({oligomer}): "
                        f"got {forces_arr.size}, expected {3 * num_atoms}."
                    )
                forces = forces_arr.reshape(num_atoms, 3)
            else:
                if forces_arr.shape != (num_atoms, 3):
                    raise ValueError(
                        f"Unexpected forces shape for '{sample_name}' ({oligomer}): "
                        f"got {forces_arr.shape}, expected ({num_atoms}, 3)."
                    )
                forces = forces_arr

            atoms_list.append(atoms)
            properties_list.append({"energy": [energy], "forces": forces})

    if shuffle:
        rng = np.random.default_rng(seed)
        perm = rng.permutation(len(atoms_list))
        atoms_list = [atoms_list[i] for i in perm]
        properties_list = [properties_list[i] for i in perm]

    db_path = f"{output_db_path}.db"
    if not os.path.isabs(db_path):
        db_path = os.path.join(os.getcwd(), db_path)

    new_dataset = spk.data.ASEAtomsData.create(
        db_path,
        distance_unit="Ang",
        property_unit_dict={"energy": "a.u.", "forces": "a.u."},
    )
    new_dataset.add_systems(property_list=properties_list, atoms_list=atoms_list)



def prepare_aimd_database(dataset):
    if spk is None:
        raise ModuleNotFoundError(
            "schnetpack is required to create an ASEAtomsData database. "
            "Install it (and its dependencies) to use prepare_aimd_database."
        )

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
    if torch is None:
        raise ModuleNotFoundError(
            "torch is required to use calc_loss_weights_spk. Install PyTorch to use it."
        )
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
    if torch is None:
        raise ModuleNotFoundError(
            "torch is required to use calc_loss_weights_visnet. Install PyTorch to use it."
        )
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
