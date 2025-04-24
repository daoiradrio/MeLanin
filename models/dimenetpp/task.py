import torch

import lightning as L
import torch.nn.functional as F

from MeLanin.models.dimenetpp.nn import DimeNetPlusPlus



class NeuralNetwork(L.LightningModule):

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
        num_warmup_steps,
        lr_decay_rate,
        #lr_reduce_factor,
        #lr_reduce_patience,
        #lr_reduce_threshold,
        num_epochs,
        batch_size,
        num_train,
        num_valid
    ):
        super().__init__()

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.num_warmup_steps = num_warmup_steps
        self.lr_decay_rate = torch.tensor(lr_decay_rate)
        #self.lr_reduce_factor = lr_reduce_factor
        #self.lr_reduce_patience = lr_reduce_patience
        #self.lr_recuce_threshold = lr_reduce_threshold

        self.max_num_decay_steps = int((num_train / batch_size * num_epochs) - num_warmup_steps)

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
        optimizer = torch.optim.AdamW(params=self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)

        def warmup_then_exp(step):
            if step < self.num_warmup_steps:
                return float(step) / float(self.num_warmup_steps)
            decay_step = step - self.num_warmup_steps
            return torch.exp(-self.lr_decay_rate * decay_step / self.max_num_decay_steps)

        lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer=optimizer,
            lr_lambda=warmup_then_exp
        )

        return {"optimizer": optimizer, "lr_scheduler": {"scheduler": lr_scheduler, "interval": "step"}}
    

    def training_step(self, batch, batch_idx):
        nuclear_charges = batch["z"]
        positions = batch["pos"]
        batch_seg = batch["batch"]
        y = batch["y"][:, 1]
        y_pred = self(nuclear_charges=nuclear_charges, positions=positions, batch_seg=batch_seg)
        y_pred = y_pred.squeeze(-1)
        loss = F.mse_loss(y_pred, y)
        self.log(name="train_loss", value=loss, batch_size=batch_seg[-1].item()+1)
        self.log(name="lr", value=self.optimizers().param_groups[0]["lr"], on_step=True)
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
