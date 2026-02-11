"""
Prepare a PhysNet-compatible .npz dataset from raw AIMD data.

Reads the same raw files used by MelaninDatamodule (trajectory.xyz,
energies.dat, forces.dat, charges.dat) and produces a single .npz file
that can be loaded directly by PhysNet's DataContainer class.

Usage:
    python -m melanin.data.prepare_physnet_data --dataset monomer
    python -m melanin.data.prepare_physnet_data --dataset monomer --output my_data.npz
"""

import os
import argparse

import numpy as np
from ase.io import read
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Locate project root (two levels up from this file: melanin/data/ -> .)
# ---------------------------------------------------------------------------
#_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
#_PROJECT_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir, os.pardir))
_DEFAULT_ASSETS_DIR = "/Users/dario/MeLanin/assets"


def prepare_physnet_npz(
    dataset: str,
    output_path: str | None = None,
    assets_dir: str = _DEFAULT_ASSETS_DIR,
) -> str:
    """Convert raw AIMD data into a PhysNet-compatible ``.npz`` file.

    Parameters
    ----------
    dataset : str
        Name of the dataset subfolder under ``assets/AIMD/``
        (e.g. ``"monomer"``).
    output_path : str or None
        Path for the output ``.npz`` file.  Defaults to
        ``{dataset}_physnet.npz`` in the current directory.
    assets_dir : str
        Base path to the ``assets/`` directory that contains ``AIMD/``
        and ``single_atom_energies/``.

    Returns
    -------
    str
        Absolute path to the written ``.npz`` file.
    """
    if output_path is None:
        output_path = f"{dataset}_physnet.npz"
    
    print(assets_dir)

    # ------------------------------------------------------------------
    # 1. Define source file paths
    # ------------------------------------------------------------------
    aimd_dir = os.path.join(assets_dir, "AIMD", dataset)
    xyz_path = os.path.join(aimd_dir, "trajectory.xyz")
    energies_path = os.path.join(aimd_dir, "energies.dat")
    forces_path = os.path.join(aimd_dir, "forces.dat")
    charges_path = os.path.join(aimd_dir, "charges.dat")
    atomrefs_path = os.path.join(assets_dir, "single_atom_energies", "atomrefs.dat")

    # ------------------------------------------------------------------
    # 2. Read trajectory (positions, atomic numbers, atom counts)
    # ------------------------------------------------------------------
    print(f"Reading trajectory from {xyz_path} ...")
    all_mols = read(xyz_path, index=":")
    num_mols = len(all_mols)
    num_atoms_per_mol = [len(mol) for mol in all_mols]
    N_max = max(num_atoms_per_mol)
    print(f"  {num_mols} molecules, N_max = {N_max}")

    # ------------------------------------------------------------------
    # 3. Build N, Z, R arrays (padded to N_max)
    # ------------------------------------------------------------------
    N = np.array(num_atoms_per_mol, dtype=np.int32)

    Z = np.zeros((num_mols, N_max), dtype=np.int32)
    R = np.zeros((num_mols, N_max, 3), dtype=np.float32)
    for i, mol in enumerate(all_mols):
        n = num_atoms_per_mol[i]
        Z[i, :n] = mol.get_atomic_numbers()
        R[i, :n, :] = mol.get_positions()

    # ------------------------------------------------------------------
    # 4. Read energies and subtract atomic reference baseline
    # ------------------------------------------------------------------
    print("Reading energies ...")
    raw_energies = np.loadtxt(energies_path, skiprows=1, usecols=4, max_rows=num_mols)

    atomrefs = np.loadtxt(atomrefs_path, usecols=(1,), dtype=np.float64)
    atomref_energy = sum(atomrefs[z] for z in all_mols[0].get_atomic_numbers())
    E = (raw_energies - atomref_energy).astype(np.float64)

    # ------------------------------------------------------------------
    # 5. Read forces
    # ------------------------------------------------------------------
    print("Reading forces ...")
    F = np.zeros((num_mols, N_max, 3), dtype=np.float32)
    mol_idx = 0
    atom_idx = 0
    # The forces file contains blocks separated by header lines.
    # Each block starts with 4 header lines, then num_atoms lines of data.
    # After the data lines there is 1 footer line before the next block.
    # Total lines per block = 4 + num_atoms + 1 = num_atoms + 5
    num_atoms = num_atoms_per_mol[0]  # constant across trajectory
    block_start = 4  # first data line in the first block
    all_forces_list = [[]]
    i = block_start
    with open(forces_path, "r") as fh:
        for j, line in tqdm(enumerate(fh), desc="  forces", leave=False):
            if i <= j < i + num_atoms:
                parts = line.split()
                fx, fy, fz = float(parts[3]), float(parts[4]), float(parts[5])
                all_forces_list[-1].append([fx, fy, fz])
            elif j >= i + num_atoms:
                all_forces_list[-1] = np.array(all_forces_list[-1], dtype=np.float32)
                if len(all_forces_list) == num_mols:
                    break
                all_forces_list.append([])
                i = i + num_atoms + 5
    # Fill the padded array
    for idx, forces in enumerate(all_forces_list):
        n = num_atoms_per_mol[idx]
        F[idx, :n, :] = forces

    # ------------------------------------------------------------------
    # 6. Read charges (partial + total)
    # ------------------------------------------------------------------
    print("Reading charges ...")
    Q = np.zeros(num_mols, dtype=np.float64)
    Qa = np.zeros((num_mols, N_max), dtype=np.float32)

    all_total_charges = []
    all_charges_list = [[]]
    i = 5  # first data line in the first block
    with open(charges_path, "r") as fh:
        for j, line in tqdm(enumerate(fh), desc="  charges", leave=False):
            parts = line.split()
            if len(parts) == 0:
                continue
            if i <= j < i + num_atoms:
                charge = float(parts[5])
                all_charges_list[-1].append(charge)
            elif j >= i + num_atoms:
                all_total_charges.append(float(parts[7]))
                all_charges_list[-1] = np.array(all_charges_list[-1], dtype=np.float32)
                if len(all_total_charges) == num_mols:
                    break
                all_charges_list.append([])
                i = i + num_atoms + 8

    for idx, charges in enumerate(all_charges_list):
        n = num_atoms_per_mol[idx]
        Qa[idx, :n] = charges
    Q[:] = np.array(all_total_charges, dtype=np.float64)

    # ------------------------------------------------------------------
    # 7. Save the .npz file
    # ------------------------------------------------------------------
    print(f"Saving to {output_path} ...")
    np.savez(
        output_path,
        N=N,    # (num_mols,)        int32
        Z=Z,    # (num_mols, N_max)  int32
        R=R,    # (num_mols, N_max, 3)  float32
        E=E,    # (num_mols,)        float64
        F=F,    # (num_mols, N_max, 3)  float32
        Q=Q,    # (num_mols,)        float64
        Qa=Qa,  # (num_mols, N_max)  float32
    )
    abs_path = os.path.abspath(output_path)
    print(f"Done. Saved {num_mols} molecules to {abs_path}")
    return abs_path


# -----------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description="Prepare a PhysNet-compatible .npz dataset from raw AIMD data."
    )
    parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Name of the AIMD dataset subfolder (e.g. 'monomer').",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .npz file path. Default: {dataset}_physnet.npz",
    )
    parser.add_argument(
        "--assets-dir",
        type=str,
        default=_DEFAULT_ASSETS_DIR,
        help=f"Base assets directory (default: {_DEFAULT_ASSETS_DIR}).",
    )
    args = parser.parse_args()
    print(args.assets_dir)
    prepare_physnet_npz(args.dataset, args.output, args.assets_dir)


if __name__ == "__main__":
    main()
