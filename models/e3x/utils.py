import jax
import e3x

import numpy as np
import jax.numpy as jnp

from ase.io import read
from pathlib import Path



def prepare_data(dataset, num_train, num_valid, key):

    # set paths
    xyz_path = f"{Path.home()}/MeLanin/data/AIMD/{dataset}/trajectory.xyz"
    energies_path = f"{Path.home()}/MeLanin/data/AIMD/{dataset}/energies.dat"
    forces_path = f"{Path.home()}/MeLanin/data/AIMD/{dataset}/forces.dat"

    # read atomic numbers and coordinates
    all_mols = read(xyz_path, index=":")
    atomic_numbers = np.array(all_mols[0].get_atomic_numbers())
    all_coords = np.array([mol.positions for mol in all_mols])
    num_mols = len(all_mols)
    num_atoms = len(all_mols[0])

    # security check
    if num_train + num_valid > num_mols:
        raise RuntimeError(f"Too much training and validation data requested.")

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
    all_forces = np.array(all_forces)
    
    # sample training and validation data
    ids = jnp.linspace(start=0, stop=num_mols-1, num=num_mols, dtype=int)
    data_ids = jax.random.choice(key, ids, shape=(num_train + num_valid,), replace=False)
    train_ids = data_ids[:num_train]
    valid_ids = data_ids[num_train:]

    train_data = {
        "atomic_numbers": atomic_numbers,
        "coords": all_coords[train_ids],
        "energy": all_energies[train_ids],
        "forces": all_forces[train_ids]
    }

    valid_data = {
        "atomic_numbers": atomic_numbers,
        "coords": all_coords[valid_ids],
        "energy": all_energies[valid_ids],
        "forces": all_forces[valid_ids]
    }

    return train_data, valid_data



def prepare_batches(data, batch_size, key):

    # determine the number of training steps per epoch.
    data_size = len(data["energy"])
    steps_per_epoch = data_size // batch_size

    # draw random permutations for fetching batches from the train data
    perms = jax.random.permutation(key, data_size)
    perms = perms[:steps_per_epoch*batch_size]
    perms = perms.reshape((steps_per_epoch, batch_size))

    # prepare entries that are identical for each batch
    num_atoms = len(data["atomic_numbers"])
    batch_segments = jnp.repeat(jnp.arange(batch_size), num_atoms)
    atomic_numbers = jnp.tile(data["atomic_numbers"], batch_size)
    offsets = jnp.arange(batch_size) * num_atoms
    dst_idx, src_idx = e3x.ops.sparse_pairwise_indices(num_atoms)
    dst_idx = (dst_idx + offsets[:, None]).reshape(-1)
    src_idx = (src_idx + offsets[:, None]).reshape(-1)

    # assemble and return batches
    return [
        {
            "atomic_numbers": atomic_numbers,
            "coords": data["coords"][perm].reshape(-1, 3),
            "energy": data["energy"][perm],
            "forces": data["forces"][perm].reshape(-1, 3),
            "dst_idx": dst_idx,
            "src_idx": src_idx,
            "batch_segments": batch_segments
        }
        for perm in perms
    ]
