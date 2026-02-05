import os

import lightning as L

from MeLanin.models.dimenetpp.data import OE62DataModule, QM9DataModule
from MeLanin.models.dimenetpp.task import TrainTask
from MeLanin.models.dimenetpp.nn import DimeNetPlusPlus



def main():
    
    # model hyperparameters
    '''
    num_hidden_channels = 64
    num_out = 1
    num_steps = 3
    interact_embed_size = 32
    interact_basis_embed_size = 8
    out_embed_size = 128
    num_spherical = 7
    num_radial = 6
    d_cut = 7.5
    '''
    num_hidden_channels = 128
    num_out = 1
    num_steps = 2
    interact_embed_size = 64
    interact_basis_embed_size = 32
    out_embed_size = 128
    num_spherical = 10
    num_radial = 10
    d_cut = 7.5

    # training hyperparameters
    dataset = "qm9"
    learning_rate = 0.0001
    weight_decay = 0.001
    num_warmup_steps = 9000
    lr_decay_rate = 10.0
    #lr_reduce_factor = 0.5
    #lr_reduce_patience = 2
    #lr_reduce_threshold = 0.001
    num_epochs = 50
    batch_size = 64
    num_train = 115000
    num_valid = 11500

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
    neural_network = DimeNetPlusPlus(
        hidden_channels=num_hidden_channels,
        out_channels=num_out,
        num_blocks=num_steps,
        int_emb_size=interact_embed_size,
        basis_emb_size=interact_basis_embed_size,
        out_emb_channels=out_embed_size,
        num_spherical=num_spherical,
        num_radial=num_radial,
        cutoff=d_cut
    )

    train_task = TrainTask(
        neural_network=neural_network,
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
        num_warmup_steps=num_warmup_steps,
        lr_decay_rate=lr_decay_rate,
        #lr_reduce_factor=lr_reduce_factor,
        #lr_reduce_patience=lr_reduce_patience,
        #lr_reduce_threshold=lr_reduce_threshold,
        num_epochs=num_epochs,
        batch_size=batch_size,
        num_train=num_train,
        num_valid=num_valid
    )

    # prepare trainer
    trainer = L.Trainer(
        accelerator="cpu",
        default_root_dir=log_dir,
        max_epochs=num_epochs,
        log_every_n_steps=1,
        logger=L.pytorch.loggers.csv_logs.CSVLogger(save_dir=log_dir),
        callbacks=L.pytorch.callbacks.ModelCheckpoint(
            filename=f"{log_dir}/best_model",
            monitor="valid_loss",
            save_top_k=1
        )
    )

    # start training
    trainer.fit(train_task, datamodule=data_module)



if __name__ == "__main__":
    main()
