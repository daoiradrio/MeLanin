import warnings
warnings.filterwarnings("ignore")

import os
import torch
import torchmetrics

import pytorch_lightning as pl
import schnetpack as spk

from MeLanin.models.painn.utils import prepare_aimd_database



def main():
    
    num_rbf = 40
    num_feats = 49
    num_interact = 3
    d_cut = 5.0
    learning_rate = 0.0005
    num_epochs = 25
    batch_size = 64
    num_train = 54000
    num_val = 5000
    num_test = 999
    dataset = "tetramer"

    with open("hyperparameters.txt", "w") as f:
        print("representation = PaiNN", file=f)
        print(f"num_rbf = {num_rbf}", file=f)
        print(f"num_feats = {num_feats}", file=f)
        print(f"num_interact = {num_interact}", file=f)
        print(f"d_cut = {d_cut}", file=f)
        print(f"learning_rate = {learning_rate}", file=f)
        print(f"num_epochs = {num_epochs}", file=f)
        print(f"batch_size = {batch_size}", file=f)
        print(f"num_train = {num_train}", file=f)
        print(f"num_val = {num_val}", file=f)
        print(f"num_test = {num_test}", file=f)
        print(f"dataset = {dataset}", file=f)

    log_dir = f"{os.getcwd()}/painn_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    if not os.path.exists(f"{dataset}.db"):
        prepare_aimd_database(dataset)
    
    melanin_data = spk.data.AtomsDataModule(
        datapath=f"{dataset}.db",
        batch_size=batch_size,
        num_train=num_train,
        num_val=num_val,
        num_test=num_test,
        distance_unit="Ang",
        transforms=[
            spk.transform.ASENeighborList(cutoff=d_cut),
            spk.transform.CastTo32()
        ],
        num_workers=1,
        pin_memory=False
    )
    melanin_data.prepare_data()
    melanin_data.setup()

    pred_energy = spk.atomistic.Atomwise(
        output_key="energy",
        n_in=num_feats,
        aggregation_mode="sum"
    )
    pred_forces = spk.atomistic.Forces(
        calc_forces=True,
        energy_key="energy",
        force_key="forces",
        calc_stress=False,
    )

    painn = spk.representation.PaiNN(
        n_atom_basis=num_feats,
        n_interactions=num_interact,
        radial_basis=spk.nn.GaussianRBF(n_rbf=num_rbf, cutoff=d_cut),
        cutoff_fn=spk.nn.CosineCutoff(d_cut),
        shared_interactions=False,
        shared_filters=False
    )

    model = spk.model.NeuralNetworkPotential(
        representation=painn,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred_energy, pred_forces],
        postprocessors=[spk.transform.CastTo64()]
    )

    output_energy = spk.task.ModelOutput(
        name="energy",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.5,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )
    output_forces = spk.task.ModelOutput(
        name="forces",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.5,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )

    task = spk.AtomisticTask(
        model=model,
        outputs=[output_energy, output_forces],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": learning_rate, "weight_decay": 0.001},
        scheduler_cls=torch.optim.lr_scheduler.ReduceLROnPlateau,
        scheduler_args={"patience": 5, "factor": 0.5, "threshold": 1e-5},
        scheduler_monitor="val_energy_MAE",
        warmup_steps=5
    )

    logger = pl.loggers.CSVLogger(save_dir=log_dir)

    callback = [
        spk.train.ModelCheckpoint(
            model_path=f"{log_dir}/best_model",
            monitor="val_energy_MAE",
            save_top_k=1
        )
    ]

    trainer = pl.Trainer(
        accelerator="cpu",
        max_epochs=num_epochs,
        default_root_dir=log_dir,
        logger=logger,
        callbacks=callback,
    )

    trainer.fit(task, datamodule=melanin_data)



if __name__ == "__main__":
    main()
