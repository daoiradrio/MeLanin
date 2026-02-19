import multiprocessing
multiprocessing.set_start_method("spawn", force=True)

import argparse
import os
import shutil
import optuna
import torch
import torchmetrics
import pytorch_lightning as pl
import torch.nn as nn
import numpy as np

import schnetpack as spk

from omegaconf import OmegaConf
from melanin.data.utils import prepare_aimd_database, calc_loss_weights_spk



class OptunaPruningCallback(pl.Callback):
    def __init__(self, trial, monitor):
        super().__init__()
        self.trial = trial
        self.monitor = monitor
        self.best = float("inf")

    def on_validation_epoch_end(self, trainer, pl_module):
        metric = trainer.callback_metrics.get(self.monitor)
        if metric is None:
            return
        value = float(metric.detach().cpu())
        if value < self.best:
            self.best = value
        epoch = trainer.current_epoch
        self.trial.report(value, step=epoch)
        if self.trial.should_prune():
            raise optuna.TrialPruned()



def build_datamodule(cfg, atomrefs):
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
                atomrefs=atomrefs,
            ),
            spk.transform.CastTo32(),
        ],
        num_workers=4 if cfg.training.device == "cuda" else 0,
        pin_memory=True if cfg.training.device == "cuda" else False,
    )
    melanin_data.prepare_data()
    melanin_data.setup()
    return melanin_data



def build_task(cfg, atomrefs, energy_weight=0.5, forces_weight=0.5):
    pred_energy = spk.atomistic.Atomwise(
        output_key="energy",
        n_in=cfg.model.num_feats,
        aggregation_mode="sum",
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
        radial_basis=spk.nn.GaussianRBF(
            n_rbf=cfg.model.num_rbf, cutoff=cfg.model.cutoff
        ),
        cutoff_fn=spk.nn.CosineCutoff(cfg.model.cutoff),
        activation=torch.nn.SiLU(),
        n_filters=1,
        nuclear_embedding=nn.Embedding(11, cfg.model.num_feats),
    )

    model = spk.model.NeuralNetworkPotential(
        representation=schnet,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred_energy, pred_forces],
        postprocessors=[
            spk.transform.CastTo64(),
            spk.transform.AddOffsets(
                "energy", atomrefs=atomrefs
            ),
        ],
    )

    output_energy = spk.task.ModelOutput(
        name="energy",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=energy_weight,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )
    output_forces = spk.task.ModelOutput(
        name="forces",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=forces_weight,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )

    task = spk.AtomisticTask(
        model=model,
        outputs=[output_energy, output_forces],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={
            "lr": cfg.training.lr,
            "weight_decay": cfg.training.weight_decay,
        },
        scheduler_cls=torch.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_args={
            "T_max": cfg.training.num_epochs - cfg.training.num_warmup_epochs,
            "eta_min": cfg.training.eta_min,
        },
        warmup_steps=cfg.data.num_train
        * cfg.training.num_warmup_epochs
        / cfg.training.batch_size,
    )
    return task



def train_and_eval(cfg, trial, energy_weight=0.5, forces_weight=0.5):
    atomrefs = torch.from_numpy(
        np.loadtxt(
            os.path.join(os.getenv("HOME"), "MeLanin/assets/single_atom_energies/atomrefs.dat"),
            usecols=(1,),
            dtype=np.float64,
        )
    )

    melanin_data = build_datamodule(cfg, atomrefs)
    task = build_task(cfg, atomrefs, energy_weight, forces_weight)

    log_dir = os.path.join(os.getcwd(), cfg.training.log_dir)
    os.makedirs(log_dir, exist_ok=True)
    shutil.copyfile(
        src=os.path.join(os.getcwd(), "config.yaml"),
        dst=os.path.join(log_dir, "config.yaml"),
    )

    pruning_cb = OptunaPruningCallback(trial, monitor="val_energy_MAE")

    accelerator = "gpu" if cfg.training.device == "cuda" else "cpu"
    devices = 1 if cfg.training.device == "cuda" else None
    trainer = pl.Trainer(
        accelerator=accelerator,
        devices=devices,
        max_epochs=cfg.training.num_epochs,
        default_root_dir=log_dir,
        logger=pl.loggers.CSVLogger(save_dir=log_dir),
        callbacks=[
            spk.train.ModelCheckpoint(
                model_path=os.path.join(log_dir, "best_model"),
                monitor="val_energy_MAE",
                save_top_k=1,
            ),
            pruning_cb,
        ],
    )

    trainer.fit(task, datamodule=melanin_data)

    return float(pruning_cb.best)



def suggest_hparams(cfg, trial):
    cfg.training.batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    cfg.training.lr = trial.suggest_float("lr", low=3e-4, high=1e-3, log=True)
    cfg.training.weight_decay = trial.suggest_float("weight_decay", low=1e-6, high=1e-3, log=True)
    cfg.training.eta_min = trial.suggest_float("eta_min", low=1e-6, high=1e-4, log=True)
    cfg.training.num_warmup_epochs = trial.suggest_categorical("num_warmup_epochs", [3, 5, 7])
    cfg.model.num_feats = trial.suggest_categorical("num_feats", [32, 64, 128])
    cfg.model.num_rbf = trial.suggest_categorical("num_rbf", [16, 24, 32])
    cfg.model.num_interact = trial.suggest_categorical("num_interact", [2, 3, 4])
    cfg.model.cutoff = trial.suggest_categorical("cutoff", [2.5, 5.0, 7.5])



def objective(base_cfg, trial, max_epochs, energy_weight=0.5, forces_weight=0.5):
    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    suggest_hparams(cfg, trial)
    cfg.training.num_epochs = max_epochs
    cfg.training.num_warmup_epochs = min(
        cfg.training.num_warmup_epochs, max_epochs - 1
    )
    cfg.training.log_dir = os.path.join(
        "schnet_logs", "optuna", f"trial_{trial.number}"
    )
    return train_and_eval(cfg, trial, energy_weight, forces_weight)



def main():
    parser = argparse.ArgumentParser(description="Optuna/ASHA tuning for SchNet.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    base_cfg = OmegaConf.load(os.path.join(os.getcwd(), args.config))

    if os.path.exists(f"{base_cfg.data.dataset}.db") is False:
        prepare_aimd_database(base_cfg.data.dataset)

    energy_weight, forces_weight = calc_loss_weights_spk(
        spk.data.ASEAtomsData(
            os.path.join(os.getenv("HOME"), "MeLanin/melanin/models/schnet", f"{base_cfg.data.dataset}.db")
        )
    )

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=5,
        reduction_factor=3,
        min_early_stopping_rate=0,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    study.optimize(lambda t: objective(base_cfg, t, args.max_epochs, energy_weight, forces_weight), n_trials=args.n_trials)

    print("Best value:", study.best_value)
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")



if __name__ == "__main__":
    main()
