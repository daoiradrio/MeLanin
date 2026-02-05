import os
import torch
import torchmetrics

import schnetpack as spk
import schnetpack.transform as trn
import pytorch_lightning as pl

from schnetpack.datasets import QM9



def main():
    qm9tut = "./qm9tut"
    if not os.path.exists("qm9tut"):
        os.makedirs(qm9tut)

    qm9data = QM9(
        "./qm9.db",
        batch_size=100,
        num_train=1000,
        num_val=1000,
        transforms=[
            trn.ASENeighborList(cutoff=5.0),
            trn.RemoveOffsets(QM9.U0, remove_mean=True, remove_atomrefs=True),
            trn.CastTo32(),
        ],
        property_units={QM9.U0: "eV"},
        num_workers=1,
        split_file=os.path.join(qm9tut, "split.npz"),
        pin_memory=True,  # set to false, when not using a GPU
        load_properties=[QM9.U0],  # only load U0 property
    )
    qm9data.prepare_data()
    qm9data.setup()

    cutoff = 5.0
    n_atom_basis = 30

    pairwise_distance = (
        spk.atomistic.PairwiseDistances()
    )  # calculates pairwise distances between atoms
    radial_basis = spk.nn.GaussianRBF(n_rbf=20, cutoff=cutoff)
    schnet = spk.representation.SchNet(
        n_atom_basis=n_atom_basis,
        n_interactions=3,
        radial_basis=radial_basis,
        cutoff_fn=spk.nn.CosineCutoff(cutoff),
    )
    pred_U0 = spk.atomistic.Atomwise(n_in=n_atom_basis, output_key=QM9.U0)

    nnpot = spk.model.NeuralNetworkPotential(
        representation=schnet,
        input_modules=[pairwise_distance],
        output_modules=[pred_U0],
        postprocessors=[
            trn.CastTo64(),
            trn.AddOffsets(QM9.U0, add_mean=True, add_atomrefs=True),
        ],
    )

    output_U0 = spk.task.ModelOutput(
        name=QM9.U0,
        loss_fn=torch.nn.MSELoss(),
        loss_weight=1.0,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )

    task = spk.task.AtomisticTask(
        model=nnpot,
        outputs=[output_U0],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": 1e-4},
    )

    callbacks = [
        spk.train.ModelCheckpoint(
            model_path=os.path.join(qm9tut, "best_inference_model"),
            save_top_k=1,
            monitor="val_loss",
        )
    ]

    trainer = pl.Trainer(
        callbacks=callbacks,
        logger=pl.loggers.TensorBoardLogger(save_dir=qm9tut),
        default_root_dir=qm9tut,
        max_epochs=3,
        accelerator="cpu"
    )
    trainer.fit(task, datamodule=qm9data)



if __name__ == "__main__":
    main()
