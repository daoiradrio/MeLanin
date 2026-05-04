import os
import torch
import torchmetrics
import random

import schnetpack as spk
import pytorch_lightning as pl
import torch.nn as nn
import numpy as np

from melanin.data.utils import prepare_aimd_database, prepare_mix_database, prepare_mix_tetramer_database
from omegaconf import OmegaConf
from ase import Atoms



RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
random.seed(RANDOM_SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



def main():

    cfg = OmegaConf.load(os.path.join(os.getcwd(), "config.yaml"))

    if cfg.data.dataset == "mix":
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64
            )
        )
        if os.path.exists(f"{cfg.data.dataset}.db") is False:
            prepare_mix_database(cfg.data.dataset)
    elif cfg.data.dataset == "mix_tetramer":
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64
            )
        )
        if os.path.exists(f"{cfg.data.dataset}.db") is False:
            prepare_mix_tetramer_database(cfg.data.dataset, mix_min_root=os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN"))
    else:
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/single_atom_energies/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64
            )
        )
        if os.path.exists(f"{cfg.data.dataset}.db") is False:
            prepare_aimd_database(cfg.data.dataset)
    
    melanin_data = spk.data.AtomsDataModule(
        datapath=os.path.join(os.getcwd(), f"{cfg.data.dataset}.db"),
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
        n_filters=3,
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

    #energy_weight, force_weight = calc_loss_weights_spk(melanin_data.train_dataset)
    energy_weight = 0.1
    force_weight = 1.0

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
                model_path=os.path.join(log_dir, "best_model.ckpt"),
                monitor="val_energy_MAE",
                save_top_k=1
            )
        ]
    )

    trainer.fit(task, datamodule=melanin_data)
    
    converter = spk.interfaces.AtomsConverter(
        neighbor_list=spk.transform.ASENeighborList(cutoff=cfg.model.cutoff),
        dtype=torch.float32
    )

    abs_errs = []
    for i in range(cfg.data.num_test):
        sample = melanin_data.test_dataset[i]
        E = sample["energy"].item()
        atoms = Atoms(
            numbers=sample["_atomic_numbers"].numpy(),
            positions=sample["_positions"].numpy()
        )
        inputs = converter(atoms)
        out = model(inputs)
        E_pred = out["energy"].item()
        abs_errs.append(np.abs(E - E_pred).item())
    with open(os.path.join(log_dir, "test_mae.dat"), "w") as f:
        print(f"{np.mean(abs_errs):.6f}", file=f)



if __name__ == "__main__":
    main()
