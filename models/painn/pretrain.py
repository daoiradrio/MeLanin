import warnings
warnings.filterwarnings("ignore")

import os
import torch
import torchmetrics

import pytorch_lightning as pl
import schnetpack as spk

from MeLanin.models.painn.utils import prepare_qmpc9_database
from MeLanin.models.painn.pooling import SetTransformerAtomwise



def main():
    
    num_rbf = 8
    num_feats = 8
    num_interact = 3
    d_cut = 5.0
    learning_rate = 0.0001
    num_epochs = 3
    batch_size = 8
    num_train = 1000
    num_valid = 100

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
        print(f"num_val = {num_valid}", file=f)

    log_dir = f"{os.getcwd()}/pretrain_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    if not os.path.exists("QMPC9.db"):
        prepare_qmpc9_database(num_train, num_valid)
    
    pretrain_data = spk.data.AtomsDataModule(
        datapath="QMPC9.db",
        batch_size=batch_size,
        num_train=num_train,
        num_val=num_valid,
        distance_unit="Ang",
        property_units={"homo": "Ha"},
        transforms=[
            spk.transform.ASENeighborList(cutoff=d_cut),
            spk.transform.CastTo32()
        ],
        num_workers=1,
        pin_memory=False
    )
    pretrain_data.prepare_data()
    pretrain_data.setup()

    pred_homo = SetTransformerAtomwise(output_key="homo", n_in=num_feats)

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
        output_modules=[pred_homo],
        postprocessors=[spk.transform.CastTo64()]
    )

    output_homo = spk.task.ModelOutput(
        name="homo",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=1.0,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()}
    )

    task = spk.AtomisticTask(
        model=model,
        outputs=[output_homo],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": learning_rate, "weight_decay": 0.001},
        scheduler_cls=torch.optim.lr_scheduler.ReduceLROnPlateau,
        scheduler_args={"patience": 2, "factor": 0.1, "threshold": 1e-4},
        scheduler_monitor="val_homo_MAE",
        warmup_steps=5
    )

    logger = pl.loggers.CSVLogger(save_dir=log_dir)

    callback = [
        spk.train.ModelCheckpoint(
            model_path=f"{log_dir}/best_model",
            monitor="val_homo_MAE",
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

    trainer.fit(task, datamodule=pretrain_data)



if __name__ == "__main__":
    main()
