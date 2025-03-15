import warnings
warnings.filterwarnings("ignore")

import os
import torch
import torchmetrics

import pytorch_lightning as pl
import schnetpack as spk

from schnetpack.datasets import QM9
from MeLanin.models.painn.representation import PaiNN
from MeLanin.models.painn.distances import PairwiseDistances



def main():
    
    # model hyperparameters
    num_rbf = 15
    num_feats = 16
    num_interact = 3
    d_cut = 7.5

    # training hyperparameters
    learning_rate = 0.001
    num_epochs = 3
    batch_size = 32
    num_train = 1000
    num_val = 100
    #num_test = 10
    weight_decay = 1e-4
    lr_sched_patience = 1
    lr_sched_threshold = 1e-3
    lr_sched_factor = 0.1
    num_warm_up_steps = 2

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
        #print(f"num_test = {num_test}", file=f)
        print(f"weight_decay = {weight_decay}", file=f)
        print(f"lr_sched_patience = {lr_sched_patience}", file=f)
        print(f"lr_sched_threshold = {lr_sched_threshold}", file=f)
        print(f"lr_sched_factor = {lr_sched_factor}", file=f)
        print(f"num_warm_up_steps = {num_warm_up_steps}", file=f)

    log_dir = f"{os.getcwd()}/painn_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    data_module = QM9(
        datapath="QM9.db",
        batch_size=batch_size,
        num_train=num_train,
        num_val=num_val,
        transforms=[
            spk.transform.ASENeighborList(cutoff=d_cut),
            spk.transform.CastTo32()
        ],
        load_properties=[QM9.alpha],
        #property_units={QM9.alpha: "Bohr^3"},
        distance_unit="Ang",
        num_workers=1,
        pin_memory=False,
    )
    data_module.prepare_data()
    data_module.setup()

    pred_pol = spk.atomistic.Atomwise(
        output_key=QM9.alpha,
        n_in=num_feats,
        aggregation_mode="avg"
    )

    painn = PaiNN(
        n_atom_basis=num_feats,
        n_interactions=num_interact,
        radial_basis=spk.nn.GaussianRBF(n_rbf=num_rbf, cutoff=d_cut),
        cutoff_fn=spk.nn.CosineCutoff(d_cut),
        shared_interactions=False,
        shared_filters=False
    )

    model = spk.model.NeuralNetworkPotential(
        representation=painn,
        input_modules=[PairwiseDistances()],
        output_modules=[pred_pol],
        postprocessors=[spk.transform.CastTo64()]
    )

    output_pol = spk.task.ModelOutput(
        name=QM9.alpha,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=1.0,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )

    task = spk.AtomisticTask(
        model=model,
        outputs=[output_pol],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={
            "lr": learning_rate,
            "weight_decay": weight_decay
        },
        scheduler_cls=torch.optim.lr_scheduler.ReduceLROnPlateau,
        scheduler_args={
            "patience": lr_sched_patience,
            "factor": lr_sched_factor,
            "threshold": lr_sched_threshold
        },
        scheduler_monitor=f"val_{QM9.alpha}_MAE",
        warmup_steps=num_warm_up_steps
    )

    logger = pl.loggers.CSVLogger(save_dir=log_dir)

    callback = [
        spk.train.ModelCheckpoint(
            model_path=f"{log_dir}/best_model",
            monitor=f"val_{QM9.alpha}_MAE",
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

    trainer.fit(task, datamodule=data_module)



if __name__ == "__main__":
    main()
