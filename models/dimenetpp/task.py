import torch

import pytorch_lightning as pl
import torch.nn.functional as F

from MeLanin.models.dimenetpp.nn import DimeNetPlusPlus



class NeuralNetwork(pl.LightningModule):

    def __init__(
        self,
        num_hidden_channels,
        num_out,
        num_steps,
        interact_embed_size,
        interact_basis_embed_size,
        out_embed_size,
        num_spherical,
        num_radial,
        d_cut,
        learning_rate,
        weight_decay,
        num_epochs,
        batch_size,
        num_train,
        num_valid
    ):
        super().__init__()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay

        self.model = DimeNetPlusPlus(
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

        self.save_hyperparameters()
    

    def forward(self, nuclear_charges, positions, batch_seg=None):
        return self.model(z=nuclear_charges, pos=positions, batch=batch_seg)
    

    def configure_optimizers(self):
        return torch.optim.AdamW(params=self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
    

    def training_step(self, batch, batch_idx):
        nuclear_charges = batch["z"]
        positions = batch["pos"]
        batch_seg = batch["batch"]
        y = batch["y"][:, 1]
        y_pred = self(nuclear_charges=nuclear_charges, positions=positions, batch_seg=batch_seg)
        y_pred = y_pred.squeeze(-1)
        loss = F.mse_loss(y_pred, y)
        self.log(name="train_loss", value=loss, batch_size=batch_seg[-1].item()+1)
        return loss


    def validation_step(self, batch, batch_idx):
        nuclear_charges = batch["z"]
        positions = batch["pos"]
        batch_seg = batch["batch"]
        y = batch["y"][:, 1]
        y_pred = self(nuclear_charges=nuclear_charges, positions=positions, batch_seg=batch_seg)
        y_pred = y_pred.squeeze(-1)
        loss = F.mse_loss(y_pred, y)
        self.log(name="valid_loss", value=loss, batch_size=batch_seg[-1].item()+1)
        return loss
