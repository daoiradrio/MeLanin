import os
import torch
import torchmetrics

import schnetpack as spk
import pytorch_lightning as pl
import torch.nn as nn
import numpy as np

from melanin.data.utils import prepare_aimd_database
from omegaconf import OmegaConf



def calc_loss_weights(dataloader):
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
    
    for batch in dataloader:
        # Energy statistics
        energies = batch['energy'] / batch['_n_atoms']  # Shape: [batch_size]
        
        batch_size = energies.shape[0]
        new_count = energy_count + batch_size
        
        sample_mean = torch.mean(energies)
        sample_m2 = torch.sum((energies - sample_mean)**2)
        
        delta = sample_mean - energy_mean
        energy_mean += delta * batch_size / new_count
        corr = batch_size * energy_count / new_count
        energy_M2 += sample_m2 + delta**2 * corr
        energy_count = new_count
        
        # Force statistics
        forces = batch['forces'].flatten()
        
        batch_size = forces.shape[0]
        new_count = force_count + batch_size
        
        sample_mean = torch.mean(forces.double(), dim=0)  # Shape: [batch_size * n_atoms * 3]
        sample_m2 = torch.sum((forces.double() - sample_mean)**2, dim=0)
        
        delta = sample_mean - force_mean
        force_mean += delta * batch_size / new_count
        corr = batch_size * force_count / new_count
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



def main():

    cfg = OmegaConf.load(os.path.join(os.getcwd(), "config.yaml"))

    atomrefs = torch.from_numpy(
        np.loadtxt(
            "/Users/dario/MeLanin/assets/single_atom_energies/atomrefs.dat",
            usecols=(1,),
            dtype=np.float64
        )
    )

    if os.path.exists(f"{cfg.data.dataset}.db") is False:
        prepare_aimd_database(cfg.data.dataset)
    melanin_data = spk.data.AtomsDataModule(
        datapath=f"{cfg.data.dataset}.db",
        batch_size=cfg.training.batch_size,
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        distance_unit="Ang",
        transforms=[
            spk.transform.ASENeighborList(cutoff=cfg.model.cutoff),
            spk.transform.RemoveOffsets(
                "energy",
                remove_atomrefs=True,
                atomrefs=atomrefs
            ),
            spk.transform.CastTo32()
        ],
        num_workers=4 if cfg.training.device == "cuda" else 0,
        pin_memory=True if cfg.training.device == "cuda" else False
    )
    melanin_data.prepare_data()
    melanin_data.setup()

    pred_energy = spk.atomistic.Atomwise(
        output_key="energy",
        n_in=cfg.model.num_feats,
        aggregation_mode="sum"
    )
    pred_forces = spk.atomistic.Forces(
        calc_forces=True,
        energy_key="energy",
        force_key="forces",
        calc_stress=False,
    )

    schnet = spk.representation.SchNet(
        n_atom_basis=cfg.model.num_feats,
        n_interactions=cfg.model.num_interact,
        shared_interactions=False,
        radial_basis=spk.nn.GaussianRBF(n_rbf=cfg.model.num_rbf, cutoff=cfg.model.cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cfg.model.cutoff),
        activation=torch.nn.SiLU(),
        n_filters=1,
        nuclear_embedding=nn.Embedding(11, cfg.model.num_feats)
    )

    model = spk.model.NeuralNetworkPotential(
        representation=schnet,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred_energy, pred_forces],
        postprocessors=[
            spk.transform.CastTo64(),
            spk.transform.AddOffsets("energy", atomrefs=atomrefs)
        ]
    )

    energy_weight, force_weight = calc_loss_weights(melanin_data.train_dataloader())
    output_energy = spk.task.ModelOutput(
        name="energy",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=energy_weight,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )
    output_forces = spk.task.ModelOutput(
        name="forces",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=force_weight,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )

    task = spk.AtomisticTask(
        model=model,
        outputs=[output_energy, output_forces],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": cfg.training.lr, "weight_decay": cfg.training.weight_decay},
        #scheduler_cls=torch.optim.lr_scheduler.ReduceLROnPlateau,
        #scheduler_args={"patience": 5, "factor": 0.5, "threshold": 1e-5},
        #scheduler_monitor="val_energy_MAE",
        scheduler_cls=torch.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_args={
            "T_max": cfg.training.num_epochs - cfg.training.num_warmup_epochs,
            "eta_min": cfg.training.eta_min
        },
        warmup_steps=cfg.data.num_train * cfg.training.num_warmup_epochs / cfg.training.batch_size
    )

    log_dir = os.path.join(os.getcwd(), cfg.training.log_dir)

    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=cfg.training.num_epochs,
        default_root_dir=log_dir,
        logger=pl.loggers.CSVLogger(save_dir=log_dir),
        callbacks=[
            spk.train.ModelCheckpoint(
                model_path=os.path.join(log_dir, "best_model"),
                monitor="val_energy_MAE",
                save_top_k=1
            )
        ]
    )

    trainer.fit(task, datamodule=melanin_data)



if __name__ == "__main__":
    main()
