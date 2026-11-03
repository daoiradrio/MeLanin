import argparse
import multiprocessing
import os
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from melanin.data.dataset import MelaninDatamodule, MixMelaninDatamodule, TetramerMelaninDatamodule
from melanin.models.spookynet import SpookyNet

multiprocessing.set_start_method("fork")



RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
random.seed(RANDOM_SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=os.path.join(os.getcwd(), "config.yaml"),
        help="Path to config.yaml used during training.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to trained checkpoint (.ckpt). Defaults to <training.log_dir>/best_model.ckpt.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (e.g. cpu or cuda). Defaults to training.device from config.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file for test MAE. Defaults to <checkpoint_dir>/test_mae.dat.",
    )
    return parser.parse_args()



def compute_neighbor_list(pos, batch, cutoff, max_num_neighbors):
    """Compute pairwise neighbor list for SpookyNet."""
    device = pos.device
    idx_i_list = []
    idx_j_list = []

    unique_batches = torch.unique(batch)
    for b in unique_batches:
        mask = batch == b
        indices = torch.where(mask)[0]
        n_atoms = indices.shape[0]

        i_idx = indices.repeat_interleave(n_atoms)
        j_idx = indices.repeat(n_atoms)
        non_self = i_idx != j_idx
        i_idx = i_idx[non_self]
        j_idx = j_idx[non_self]

        pos_i = pos[i_idx]
        pos_j = pos[j_idx]
        dist = torch.norm(pos_j - pos_i, dim=-1)

        within_cutoff = dist < cutoff
        i_idx = i_idx[within_cutoff]
        j_idx = j_idx[within_cutoff]

        if max_num_neighbors is not None and max_num_neighbors > 0:
            for atom_idx in indices:
                atom_mask = i_idx == atom_idx
                if atom_mask.sum() > max_num_neighbors:
                    atom_neighbors = j_idx[atom_mask]
                    neighbor_dists = torch.norm(
                        pos[atom_neighbors] - pos[atom_idx].unsqueeze(0),
                        dim=-1,
                    )
                    _, topk_indices = torch.topk(
                        neighbor_dists, k=max_num_neighbors, largest=False
                    )
                    atom_positions = torch.where(atom_mask)[0]
                    mask_to_keep = torch.zeros_like(atom_mask)
                    mask_to_keep[atom_positions[topk_indices]] = True
                    i_idx = i_idx[~atom_mask | mask_to_keep]
                    j_idx = j_idx[~atom_mask | mask_to_keep]

        idx_i_list.append(i_idx)
        idx_j_list.append(j_idx)

    if len(idx_i_list) > 0:
        idx_i = torch.cat(idx_i_list)
        idx_j = torch.cat(idx_j_list)
    else:
        idx_i = torch.tensor([], dtype=torch.long, device=device)
        idx_j = torch.tensor([], dtype=torch.long, device=device)

    return idx_i, idx_j



def _build_data_module(cfg):
    if str(cfg.data.dataset).lower() == "mix":
        return MixMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path,
        )
    
    if str(cfg.data.dataset).lower() == "mix_tetramer":
        return TetramerMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path,
        )

    return MelaninDatamodule(
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        dataset=cfg.data.dataset,
        data_path=cfg.data.data_path,
    )



def _build_model(cfg):
    spookynet_args = dict(
        activation=cfg.model.activation,
        num_features=cfg.model.num_features,
        num_basis_functions=cfg.model.num_basis_functions,
        num_modules=cfg.model.num_modules,
        num_residual_electron=cfg.model.num_residual_electron,
        num_residual_pre=cfg.model.num_residual_pre,
        num_residual_local_x=cfg.model.num_residual_local_x,
        num_residual_local_s=cfg.model.num_residual_local_s,
        num_residual_local_p=cfg.model.num_residual_local_p,
        num_residual_local_d=cfg.model.num_residual_local_d,
        num_residual_local=cfg.model.num_residual_local,
        num_residual_nonlocal_q=cfg.model.num_residual_nonlocal_q,
        num_residual_nonlocal_k=cfg.model.num_residual_nonlocal_k,
        num_residual_nonlocal_v=cfg.model.num_residual_nonlocal_v,
        num_residual_post=cfg.model.num_residual_post,
        num_residual_output=cfg.model.num_residual_output,
        basis_functions=cfg.model.basis_functions,
        exp_weighting=cfg.model.exp_weighting,
        cutoff=cfg.model.cutoff,
        lr_cutoff=cfg.model.lr_cutoff,
        use_zbl_repulsion=cfg.model.use_zbl_repulsion,
        use_electrostatics=cfg.model.use_electrostatics,
        use_d4_dispersion=cfg.model.use_d4_dispersion,
        use_irreps=cfg.model.use_irreps,
        use_nonlinear_embedding=cfg.model.use_nonlinear_embedding,
        use_nonlocal_attention=cfg.model.use_nonlocal_attention,
        compute_d4_atomic=cfg.model.compute_d4_atomic,
        module_keep_prob=cfg.model.module_keep_prob,
        Zmax=cfg.model.Zmax,
        zero_init=cfg.model.zero_init,
    )
    return SpookyNet(**spookynet_args)



def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    device = torch.device(args.device) if args.device is not None else torch.device(cfg.training.device)

    data_module = _build_data_module(cfg)
    test_dataloader = DataLoader(
        data_module.test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if device.type == "cuda" else 0,
        persistent_workers=True if device.type == "cuda" else False,
        pin_memory=True if device.type == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )

    model = _build_model(cfg)
    default_ckpt = os.path.join(os.getcwd(), "best_model.ckpt")
    ckpt_path = args.checkpoint if args.checkpoint is not None else default_ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(dtype=torch.float32, device=device)
    model.eval()

    energy_abs_err_sum = 0.0
    forces_abs_err_sum = 0.0
    num_structures = 0

    for data, N, E, F, Q, _Qa in tqdm(test_dataloader, leave=False):
        N = N.float().to(device)
        Z = data["z"].to(device)
        R = data["pos"].to(device)
        batch_seg = data["batch"].to(device)
        E = E.squeeze().to(device)
        F = F.to(device)

        Q_total = Q.to(device)
        if Q_total.dim() == 2:
            Q_total = Q_total.squeeze(-1)
        S_total = torch.zeros(cfg.training.batch_size, device=R.device, dtype=R.dtype)

        idx_i, idx_j = compute_neighbor_list(
            R, batch_seg, cfg.model.cutoff, cfg.model.max_num_neighbors
        )

        R.requires_grad_(True)
        energy, forces, _dipole, _f, _ea, _qa, _ea_rep, _ea_ele, _ea_vdw, _pa, _c6 = model(
            Z=Z,
            Q=Q_total,
            S=S_total,
            R=R,
            idx_i=idx_i,
            idx_j=idx_j,
            num_batch=cfg.training.batch_size,
            batch_seg=batch_seg,
            create_graph=False,
            use_forces=True,
            use_dipole=False,
        )

        batch_size = E.shape[0]
        num_structures += batch_size

        energy_abs_err_sum += torch.abs(energy - E).sum().item()

        f_abs_per_atom = torch.abs(forces - F).mean(dim=-1)
        f_abs_per_structure = torch.zeros(batch_size, device=device)
        f_abs_per_structure.index_add_(0, batch_seg, f_abs_per_atom)
        f_abs_per_structure = f_abs_per_structure / N
        forces_abs_err_sum += f_abs_per_structure.sum().item()

    test_energy_mae = energy_abs_err_sum / num_structures
    test_forces_mae = forces_abs_err_sum / num_structures

    '''
    output_path = (
        args.output
        if args.output is not None
        else os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "test_mae.dat")
    )
    with open(output_path, "w") as f:
        print(f"energy_mae {test_energy_mae:.8f}", file=f)
        print(f"forces_mae {test_forces_mae:.8f}", file=f)
    '''

    print(f"Test energy MAE: {test_energy_mae:.8f}")
    print(f"Test forces MAE: {test_forces_mae:.8f}")
    #print(f"Wrote: {output_path}")



if __name__ == "__main__":
    main()
