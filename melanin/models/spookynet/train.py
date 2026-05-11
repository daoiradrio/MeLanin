import multiprocessing
multiprocessing.set_start_method("fork")

import os
import torch
import shutil

from omegaconf import OmegaConf
from melanin.models.spookynet import SpookyNet
from melanin.data.dataset import MelaninDatamodule, MixMelaninDatamodule, TetramerMelaninDatamodule
from torch.utils.data import DataLoader
from math import ceil
from tqdm import tqdm



torch.manual_seed(42)



def compute_neighbor_list(pos, batch, cutoff, max_num_neighbors):
    """
    Compute pairwise neighbor list for SpookyNet.
    
    Args:
        pos: atomic positions [N, 3]
        batch: batch indices [N]
        cutoff: cutoff distance
        max_num_neighbors: maximum number of neighbors per atom
        
    Returns:
        idx_i: source atom indices [P]
        idx_j: target atom indices [P]
    """
    # Compute pairwise distances
    N = pos.shape[0]
    device = pos.device
    
    # Create all pairs within the same batch
    idx_i_list = []
    idx_j_list = []
    
    # Get unique batch indices
    unique_batches = torch.unique(batch)
    
    for b in unique_batches:
        # Get atom indices for this batch
        mask = (batch == b)
        indices = torch.where(mask)[0]
        n_atoms = indices.shape[0]
        
        # Create all pairs and remove self-interactions (i == j)
        i_idx = indices.repeat_interleave(n_atoms)
        j_idx = indices.repeat(n_atoms)
        non_self = i_idx != j_idx
        i_idx = i_idx[non_self]
        j_idx = j_idx[non_self]
        
        # Compute distances for this batch
        pos_i = pos[i_idx]
        pos_j = pos[j_idx]
        dist = torch.norm(pos_j - pos_i, dim=-1)
        
        # Filter by cutoff
        within_cutoff = dist < cutoff
        i_idx = i_idx[within_cutoff]
        j_idx = j_idx[within_cutoff]
        
        # Optionally limit number of neighbors per atom
        if max_num_neighbors is not None and max_num_neighbors > 0:
            # For each atom, keep only the closest neighbors
            for atom_idx in indices:
                atom_mask = i_idx == atom_idx
                if atom_mask.sum() > max_num_neighbors:
                    # Get distances for this atom's neighbors
                    atom_neighbors = j_idx[atom_mask]
                    neighbor_dists = torch.norm(
                        pos[atom_neighbors] - pos[atom_idx].unsqueeze(0), 
                        dim=-1
                    )
                    # Keep only the closest max_num_neighbors
                    _, topk_indices = torch.topk(
                        neighbor_dists, 
                        k=max_num_neighbors, 
                        largest=False
                    )
                    # Update the neighbor list
                    atom_positions = torch.where(atom_mask)[0]
                    mask_to_keep = torch.zeros_like(atom_mask)
                    mask_to_keep[atom_positions[topk_indices]] = True
                    i_idx = i_idx[~atom_mask | mask_to_keep]
                    j_idx = j_idx[~atom_mask | mask_to_keep]
        
        idx_i_list.append(i_idx)
        idx_j_list.append(j_idx)
    
    # Concatenate all batches
    if len(idx_i_list) > 0:
        idx_i = torch.cat(idx_i_list)
        idx_j = torch.cat(idx_j_list)
    else:
        idx_i = torch.tensor([], dtype=torch.long, device=device)
        idx_j = torch.tensor([], dtype=torch.long, device=device)
    
    return idx_i, idx_j



def main():
    cfg = OmegaConf.load(os.path.join(os.getcwd(), "config.yaml"))

    if str(cfg.data.dataset).lower() == "mix":
        data_module = MixMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path
        )
    elif str(cfg.data.dataset).lower() == "mix_tetramer":
        data_module = TetramerMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path
        )
    else:
        data_module = MelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            dataset=cfg.data.dataset,
            data_path=cfg.data.data_path
        )

    train_dataloader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )
    val_dataloader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )
    test_dataloader = DataLoader(
        data_module.test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )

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
    model = SpookyNet(**spookynet_args)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to(dtype=torch.float32, device=torch.device(cfg.training.device))

    print()
    print(f"Number of trainable parameters: {num_params}")
    print()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr_max,
        weight_decay=cfg.training.weight_decay
    )
    
    lr_warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=cfg.training.lr_start/cfg.training.lr_max,
        total_iters=cfg.training.num_warmup_epochs
    )
    lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=cfg.training.num_epochs - cfg.training.num_warmup_epochs,
        eta_min=cfg.training.eta_min
    )

    mse_fn = torch.nn.MSELoss()
    mae_fn = torch.nn.L1Loss()

    chkpt_dir = os.path.join(os.getcwd(), cfg.training.log_dir)
    if not os.path.exists(chkpt_dir):
        os.makedirs(chkpt_dir)
    
    shutil.copyfile(
        src=os.path.join(os.getcwd(), "config.yaml"),
        dst=os.path.join(os.getcwd(), cfg.training.log_dir, "config.yaml")
    )
    with open(os.path.join(chkpt_dir, "metrics.csv"), "w") as f:
        print("epoch,train_mse,train_mae,val_mse,val_mae,lr", file=f)

    min_val_mae = 1000000
    num_train_batches = ceil(cfg.data.num_train / cfg.training.batch_size)
    num_val_batches = ceil(cfg.data.num_val / cfg.training.batch_size)
    for epoch in range(cfg.training.num_epochs):
        train_mse = 0
        train_mae = 0
        val_mse = 0
        val_mae = 0
        model.train()
        for i, (data, N, E, F, Q, Qa) in tqdm(enumerate(train_dataloader), total=num_train_batches, leave=False):
            # Prepare SpookyNet inputs
            N = N.float().to(torch.device(cfg.training.device))
            Z = data["z"].to(torch.device(cfg.training.device))
            R = data["pos"].to(torch.device(cfg.training.device))
            batch_seg = data["batch"].to(torch.device(cfg.training.device))
            E = E.squeeze().to(torch.device(cfg.training.device))
            F = F.to(torch.device(cfg.training.device))
            
            # Get total charge and spin for each molecule
            # Default to zero if not provided
            Q_total = Q.to(torch.device(cfg.training.device))
            if Q_total.dim() == 2:
                Q_total = Q_total.squeeze(-1)
            
            # Spin defaults to 0 (singlet)
            S_total = torch.zeros(cfg.training.batch_size, device=R.device, dtype=R.dtype)
            
            # Compute neighbor list
            idx_i, idx_j = compute_neighbor_list(
                R, batch_seg, cfg.model.cutoff, cfg.model.max_num_neighbors
            )
            
            # Enable gradient for positions
            R.requires_grad_(True)
            
            optimizer.zero_grad()
            
            # Forward pass - SpookyNet returns (energy, forces, dipole, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6)
            energy, forces, dipole, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6 = model(
                Z=Z,
                Q=Q_total,
                S=S_total,
                R=R,
                idx_i=idx_i,
                idx_j=idx_j,
                num_batch=cfg.training.batch_size,
                batch_seg=batch_seg,
                create_graph=True,
                use_forces=True,
                use_dipole=False
            )
            
            # Compute force loss
            F_diff = (forces - F)**2
            F_sample_mse = F_diff.mean(dim=-1)
            F_batch_mse = torch.zeros(cfg.training.batch_size, device=F_sample_mse.device)
            F_batch_mse.index_add_(0, batch_seg, F_sample_mse)
            F_mse = (F_batch_mse / N).mean()
            
            # Compute energy loss
            mae = mae_fn(energy, E)
            mse = mse_fn(energy, E) + F_mse
            
            # Backward pass
            mse.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            
            train_mse += (mse.detach() - train_mse) / (i + 1)
            train_mae += (mae.detach() - train_mae) / (i + 1)
            
            optimizer.step()
            
        model.eval()
        for i, (data, N, E, F, Q, Qa) in tqdm(enumerate(val_dataloader), total=num_val_batches, leave=False):
            # Prepare SpookyNet inputs
            N = N.float().to(torch.device(cfg.training.device))
            Z = data["z"].to(torch.device(cfg.training.device))
            R = data["pos"].to(torch.device(cfg.training.device))
            batch_seg = data["batch"].to(torch.device(cfg.training.device))
            E = E.squeeze().to(torch.device(cfg.training.device))
            F = F.to(torch.device(cfg.training.device))
                
            # Get total charge and spin for each molecule
            Q_total = Q.to(torch.device(cfg.training.device))
            if Q_total.dim() == 2:
                Q_total = Q_total.squeeze(-1)
                
            # Spin defaults to 0 (singlet)
            S_total = torch.zeros(cfg.training.batch_size, device=R.device, dtype=R.dtype)
                
            # Compute neighbor list
            idx_i, idx_j = compute_neighbor_list(
                R, batch_seg, cfg.model.cutoff, cfg.model.max_num_neighbors
            )
                
            # Enable gradient for positions
            R.requires_grad_(True)
                
            # Forward pass
            energy, forces, dipole, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6 = model(
                Z=Z,
                Q=Q_total,
                S=S_total,
                R=R,
                idx_i=idx_i,
                idx_j=idx_j,
                num_batch=cfg.training.batch_size,
                batch_seg=batch_seg,
                #create_graph=False,
                use_forces=True,
                use_dipole=False
            )
                
            # Compute force loss
            F_diff = (forces - F)**2
            F_sample_mse = F_diff.mean(dim=-1)
            F_batch_mse = torch.zeros(cfg.training.batch_size, device=F_sample_mse.device)
            F_batch_mse.index_add_(0, batch_seg, F_sample_mse)
            F_mse = (F_batch_mse / N).mean()
                
            # Compute energy loss
            mae = mae_fn(energy, E)
            mse = mse_fn(energy, E) + F_mse
                
            val_mse += (mse.detach() - val_mse) / (i + 1)
            val_mae += (mae.detach() - val_mae) / (i + 1)
        '''
        with torch.no_grad():
            for i, (data, N, E, F, Q, Qa) in tqdm(enumerate(val_dataloader), total=num_val_batches, leave=False):
                # Prepare SpookyNet inputs
                Z = data["z"].to(torch.device(cfg.training.device))
                R = data["pos"].to(torch.device(cfg.training.device))
                batch_seg = data["batch"].to(torch.device(cfg.training.device))
                E = E.squeeze().to(torch.device(cfg.training.device))
                F = F.to(torch.device(cfg.training.device))
                
                # Get total charge and spin for each molecule
                Q_total = Q.to(torch.device(cfg.training.device))
                if Q_total.dim() == 2:
                    Q_total = Q_total.squeeze(-1)
                
                # Spin defaults to 0 (singlet)
                S_total = torch.zeros(cfg.training.batch_size, device=R.device, dtype=R.dtype)
                
                # Compute neighbor list
                idx_i, idx_j = compute_neighbor_list(
                    R, batch_seg, cfg.model.cutoff, cfg.model.max_num_neighbors
                )
                
                # Enable gradient for positions
                R.requires_grad_(True)
                
                # Forward pass
                energy, forces, dipole, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6 = model(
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
                    use_dipole=False
                )
                
                # Compute force loss
                F_diff = (forces - F)**2
                F_sample_mse = F_diff.mean(dim=-1)
                F_batch_mse = torch.zeros(cfg.training.batch_size, device=F_sample_mse.device)
                F_batch_mse.index_add_(0, batch_seg, F_sample_mse)
                F_mse = (F_batch_mse / N).mean()
                
                # Compute energy loss
                mae = mae_fn(energy, E)
                mse = mse_fn(energy, E) + F_mse
                
                val_mse += (mse - val_mse) / (i + 1)
                val_mae += (mae - val_mae) / (i + 1)
        '''
                
        if epoch < cfg.training.num_warmup_epochs:
            lr_warmup.step()
        else:
            lr_decay.step()
            
        if val_mae < min_val_mae:
            torch.save(model.state_dict(), os.path.join(chkpt_dir, f"best_model.ckpt"))
            min_val_mae = val_mae
            
        if (epoch + 1) % 5 == 0:
            torch.save(model.state_dict(), os.path.join(chkpt_dir, f"model_{epoch + 1}_epochs.ckpt"))
            
        print(f"Epoch {epoch + 1:3d}: {train_mse:10.5f} {train_mae:10.5f} {val_mse:10.5f} {val_mae:10.5f} {optimizer.param_groups[0]['lr']:15.8f}")
        with open(os.path.join(chkpt_dir, "metrics.csv"), "a") as f:
            print(f"{epoch+1},{train_mse:.8f},{train_mae:.8f},{val_mse:.8f},{val_mae:.8f},{optimizer.param_groups[0]['lr']:.8f}", file=f)
    
    # Test evaluation
    num_test_batches = ceil(cfg.data.num_test / cfg.training.batch_size)
    test_mse = 0
    test_mae = 0
    model.eval()
    for i, (data, N, E, F, Q, Qa) in tqdm(enumerate(test_dataloader), total=num_test_batches, leave=False):
        # Prepare SpookyNet inputs
        N = N.float().to(torch.device(cfg.training.device))
        Z = data["z"].to(torch.device(cfg.training.device))
        R = data["pos"].to(torch.device(cfg.training.device))
        batch_seg = data["batch"].to(torch.device(cfg.training.device))
        E = E.squeeze().to(torch.device(cfg.training.device))
        F = F.to(torch.device(cfg.training.device))
            
        # Get total charge and spin for each molecule
        Q_total = Q.to(torch.device(cfg.training.device))
        if Q_total.dim() == 2:
            Q_total = Q_total.squeeze(-1)
            
        # Spin defaults to 0 (singlet)
        S_total = torch.zeros(cfg.training.batch_size, device=R.device, dtype=R.dtype)
            
        # Compute neighbor list
        idx_i, idx_j = compute_neighbor_list(
            R, batch_seg, cfg.model.cutoff, cfg.model.max_num_neighbors
        )
            
        # Enable gradient for positions
        R.requires_grad_(True)
            
        # Forward pass
        energy, forces, dipole, f, ea, qa, ea_rep, ea_ele, ea_vdw, pa, c6 = model(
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
            use_dipole=False
        )
            
        # Compute force loss
        F_diff = (forces - F)**2
        F_sample_mse = F_diff.mean(dim=-1)
        F_batch_mse = torch.zeros(cfg.training.batch_size, device=F_sample_mse.device)
        F_batch_mse.index_add_(0, batch_seg, F_sample_mse)
        F_mse = (F_batch_mse / N).mean()
            
        # Compute energy loss
        mae = mae_fn(energy, E)
        mse = mse_fn(energy, E) + F_mse
            
        test_mse += (mse.detach() - test_mse) / (i + 1)
        test_mae += (mae.detach() - test_mae) / (i + 1)
            
    print()
    print(f"Test MSE = {test_mse:10.5f}, Test MAE = {test_mae:10.5f}")



if __name__ == "__main__":
    main()
