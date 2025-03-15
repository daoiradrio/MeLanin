import os

import pytorch_lightning as pl

from MeLanin.models.dimenetpp.data import OE62DataModule, QM9DataModule
from MeLanin.models.dimenetpp.task import NeuralNetwork



def main():
    
    # model hyperparameters
    num_hidden_channels = 16
    num_out = 1
    num_steps = 3
    interact_embed_size = 8
    interact_basis_embed_size = 16
    out_embed_size = 16
    num_spherical = 6
    num_radial = 10
    d_cut = 7.5

    # training hyperparameters
    dataset = "qm9"
    learning_rate = 0.0005
    weight_decay = 0.001
    num_epochs = 20
    batch_size = 32
    num_train = 15000
    num_valid = 1000

    # prepare log directory
    log_dir = f"{os.getcwd()}/dimenet_logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)

    # prepare data
    if dataset == "oe62":
        data_module = OE62DataModule(
            num_train=num_train,
            num_valid=num_valid,
            batch_size=batch_size,
            d_cut=d_cut
        )
    elif dataset == "qm9":
        data_module = QM9DataModule(
            num_train=num_train,
            num_valid=num_valid,
            batch_size=batch_size,
            d_cut=d_cut
        )

    # prepare model
    train_task = NeuralNetwork(
        num_hidden_channels=num_hidden_channels,
        num_out=num_out,
        num_steps=num_steps,
        interact_embed_size=interact_embed_size,
        interact_basis_embed_size=interact_basis_embed_size,
        out_embed_size=out_embed_size,
        num_spherical=num_spherical,
        num_radial=num_radial,
        d_cut=d_cut,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        num_epochs=num_epochs,
        batch_size=batch_size,
        num_train=num_train,
        num_valid=num_valid
    )

    # prepare trainer
    trainer = pl.Trainer(
        accelerator="cpu",
        default_root_dir=log_dir,
        max_epochs=num_epochs,
        log_every_n_steps=1,
        logger=pl.loggers.CSVLogger(save_dir=log_dir),
        callbacks=pl.callbacks.ModelCheckpoint(
            filename=f"{log_dir}/best_model",
            monitor="valid_loss",
            save_top_k=1
        )
    )

    # start training
    trainer.fit(train_task, datamodule=data_module)



if __name__ == "__main__":
    main()
