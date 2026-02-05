import warnings
warnings.filterwarnings("ignore")
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch

from data import QM9DataModule, collate
from model import DimeNetPlusPlus
from omegaconf import OmegaConf
from torch.utils.data import DataLoader



def main():
    cfg = OmegaConf.load(os.path.join(os.getcwd(), "config.yaml"))
    cli_cfg = OmegaConf.from_dotlist(os.sys.argv[1:])
    cfg = OmegaConf.merge(cfg, cli_cfg)

    data_module = QM9DataModule(
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val
    )

    train_dataloader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=collate
    )
    val_dataloader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=collate
    )

    model = DimeNetPlusPlus(**cfg.model)
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    model.to(torch.device(cfg.training.device))

    print()
    print(f"Number of trainable parameters: {num_params}")
    print()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr_max,
        weight_decay=cfg.training.weight_decay
    )
    
    num_steps = int(cfg.training.num_epochs * cfg.data.num_train / cfg.training.batch_size)
    num_warmup_steps = int(0.05 * num_steps)
    lr_warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=cfg.training.lr_start/cfg.training.lr_max,
        total_iters=num_warmup_steps
    )
    lr_decay = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        threshold_mode="abs",
        threshold=cfg.training.lr_sched_threshold,
        factor=cfg.training.lr_sched_factor,
        patience=cfg.training.lr_sched_patience,
        cooldown=cfg.training.lr_sched_cooldown
    )

    mse_fn = torch.nn.MSELoss()
    mae_fn = torch.nn.L1Loss()

    chkpt_dir = os.path.join(os.getcwd(), "dimenet_logs")
    if not os.path.exists(chkpt_dir):
        os.makedirs(chkpt_dir)

    with open(os.path.join(chkpt_dir, "metrics.csv"), "w") as f:
        print("epoch,train_mse,train_mae,val_mse,val_mae,lr", file=f)

    lr_warmup.step()
    min_val_mae = 1000000
    for epoch in range(cfg.training.num_epochs):
        train_mse = 0
        train_mae = 0
        val_mse = 0
        val_mae = 0
        model.train()
        for i, (Z, R, B, E) in enumerate(train_dataloader):
            Z = Z.to(torch.device(cfg.training.device))
            R = R.to(torch.device(cfg.training.device))
            B = B.to(torch.device(cfg.training.device))
            E = E.to(torch.device(cfg.training.device))
            optimizer.zero_grad()
            E_pred = model(Z, R, B)
            mae = mae_fn(E_pred, E)
            mse = mse_fn(E_pred, E)
            mse.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            train_mse += (mse.detach() - train_mse) / (i + 1)
            train_mae += (mae.detach() - train_mae) / (i + 1)
            optimizer.step()
            lr_warmup.step()
        with torch.no_grad():
            model.eval()
            for i, (Z, R, B, E) in enumerate(val_dataloader):
                Z = Z.to(torch.device(cfg.training.device))
                R = R.to(torch.device(cfg.training.device))
                B = B.to(torch.device(cfg.training.device))
                E = E.to(torch.device(cfg.training.device))
                E_pred = model(Z, R, B)
                mae = mae_fn(E_pred, E)
                mse = mse_fn(E_pred, E)
                val_mse += (mse - val_mse) / (i + 1)
                val_mae += (mae - val_mae) / (i + 1)
            lr_decay.step(val_mae)
        if val_mae < min_val_mae:
            torch.save(model.state_dict(), os.path.join(chkpt_dir, "model.ckpt"))
            min_val_mae = val_mae
        print(f"Epoch {epoch + 1:3d}: {train_mse:10.5f} {train_mae:10.5f} {val_mse:10.5f} {val_mae:10.5f} {optimizer.param_groups[0]['lr']:15.8f}")
        with open(os.path.join(chkpt_dir, "metrics.csv"), "a") as f:
            print(f"{epoch+1},{train_mse:.8f},{train_mae:.8f},{val_mse:.8f},{val_mae:.8f},{optimizer.param_groups[0]['lr']:.8f}", file=f)



if __name__ == "__main__":
    main()
