import argparse
import os
import shutil
import multiprocessing
import torch
import optuna

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm
from math import ceil
from melanin.models.visnet import create_model
from melanin.data.dataset import MelaninDatamodule
from melanin.data.utils import calc_loss_weights_visnet



multiprocessing.set_start_method("fork", force=True)



def build_dataloaders(cfg):
    data_module = MelaninDatamodule(
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        dataset=cfg.data.dataset,
        data_path=cfg.data.data_path,
    )

    train_dataloader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )
    val_dataloader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )
    return train_dataloader, val_dataloader



def train_and_eval(cfg, trial, data_module, energy_weight, force_weight):
    train_dataloader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )
    val_dataloader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if cfg.training.device == "cuda" else 0,
        persistent_workers=True if cfg.training.device == "cuda" else False,
        pin_memory=True if cfg.training.device == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )

    model = create_model(cfg)
    model.to(torch.device(cfg.training.device))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.training.lr_max,
        weight_decay=cfg.training.weight_decay,
    )

    lr_warmup = torch.optim.lr_scheduler.LinearLR(
        optimizer,
        start_factor=cfg.training.lr_start / cfg.training.lr_max,
        total_iters=cfg.training.num_warmup_epochs,
    )
    lr_decay = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer=optimizer,
        T_max=max(1, cfg.training.num_epochs - cfg.training.num_warmup_epochs),
        eta_min=cfg.training.eta_min,
    )

    mse_fn = torch.nn.MSELoss()
    mae_fn = torch.nn.L1Loss()

    chkpt_dir = os.path.join(os.getcwd(), cfg.training.log_dir)
    if not os.path.exists(chkpt_dir):
        os.makedirs(chkpt_dir)
    shutil.copyfile(
        src=os.path.join(os.getcwd(), "config.yaml"),
        dst=os.path.join(chkpt_dir, "config.yaml"),
    )

    min_val_mae = float("inf")
    num_train_batches = ceil(cfg.data.num_train / cfg.training.batch_size)
    num_val_batches = ceil(cfg.data.num_val / cfg.training.batch_size)

    for epoch in range(cfg.training.num_epochs):
        model.train()
        for i, (data, N, E, F, Q, Qa) in tqdm(
            enumerate(train_dataloader), total=num_train_batches, leave=False
        ):
            data["z"] = data["z"].to(torch.device(cfg.training.device))
            data["pos"] = data["pos"].to(torch.device(cfg.training.device))
            data["batch"] = data["batch"].to(torch.device(cfg.training.device))
            N = N.to(torch.device(cfg.training.device))
            E = E.to(torch.device(cfg.training.device))
            F = F.to(torch.device(cfg.training.device))
            data["pos"].requires_grad_(True)
            optimizer.zero_grad()
            E_pred, F_pred = model(data)
            F_diff = (F_pred - F) ** 2
            F_sample_mse = F_diff.mean(dim=-1)
            F_batch_mse = torch.zeros(cfg.training.batch_size, device=F_sample_mse.device)
            F_batch_mse.index_add_(0, data["batch"], F_sample_mse)
            F_mse = (F_batch_mse / N).mean()
            mse = energy_weight * mse_fn(E_pred, E) + force_weight * F_mse
            mse.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=100.0)
            optimizer.step()

        model.eval()
        val_mae = 0
        for i, (data, N, E, F, Q, Qa) in tqdm(
            enumerate(val_dataloader), total=num_val_batches, leave=False
        ):
            data["z"] = data["z"].to(torch.device(cfg.training.device))
            data["pos"] = data["pos"].to(torch.device(cfg.training.device))
            data["batch"] = data["batch"].to(torch.device(cfg.training.device))
            N = N.to(torch.device(cfg.training.device))
            E = E.to(torch.device(cfg.training.device))
            F = F.to(torch.device(cfg.training.device))
            data["pos"].requires_grad_(True)
            E_pred, F_pred = model(data)
            mae = mae_fn(E_pred, E)
            val_mae += (mae.detach() - val_mae) / (i + 1)

        if epoch < cfg.training.num_warmup_epochs:
            lr_warmup.step()
        else:
            lr_decay.step()

        if val_mae < min_val_mae:
            min_val_mae = val_mae

        trial.report(float(val_mae), step=epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    return float(min_val_mae)



def suggest_hparams(cfg, trial):
    possible_heads = [h for h in [2, 4, 8] if cfg.model.hidden_channels % h == 0]
    cfg.training.batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    cfg.training.lr_max = trial.suggest_float("lr_max", low=3e-4, high=1e-3, log=True)
    cfg.training.lr_start = trial.suggest_float("lr_start", low=1e-6, high=1e-4, log=True)
    cfg.training.eta_min = trial.suggest_float("eta_min", low=1e-6, high=1e-4, log=True)
    cfg.training.weight_decay = trial.suggest_float("weight_decay", low=1e-6, high=1e-3, log=True)
    cfg.training.num_warmup_epochs = trial.suggest_categorical("num_warmup_epochs", [2, 5, 10])
    cfg.model.hidden_channels = trial.suggest_categorical("hidden_channels", [32, 64, 128])
    cfg.model.num_heads = trial.suggest_categorical("num_heads", possible_heads)
    cfg.model.num_layers = trial.suggest_categorical("num_layers", [2, 3, 4])
    cfg.model.num_rbf = trial.suggest_categorical("num_rbf", [25, 32])
    cfg.model.lmax = trial.suggest_categorical("lmax", [1, 2])
    cfg.model.cutoff = trial.suggest_categorical("cutoff", [2.5, 5.0, 7.5])



def objective(base_cfg, trial, max_epochs, data_module, energy_weight, force_weight):
    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    suggest_hparams(cfg, trial)
    cfg.training.num_epochs = max_epochs
    cfg.training.log_dir = os.path.join("visnet_logs", "optuna", f"trial_{trial.number}")
    return train_and_eval(cfg, trial, data_module, energy_weight, force_weight)



def main():
    parser = argparse.ArgumentParser(description="Optuna/ASHA tuning for ViSNet.")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)

    base_cfg = OmegaConf.load(os.path.join(os.getcwd(), args.config))

    data_module = MelaninDatamodule(
        num_train=base_cfg.data.num_train,
        num_val=base_cfg.data.num_val,
        num_test=base_cfg.data.num_test,
        dataset=base_cfg.data.dataset,
        data_path=base_cfg.data.data_path,
    )

    energy_weight, force_weight = calc_loss_weights_visnet(data_module.train_dataset)

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=5,
        reduction_factor=3,
        min_early_stopping_rate=0,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)

    study.optimize(lambda t: objective(base_cfg, t, args.max_epochs, data_module, energy_weight, force_weight), n_trials=args.n_trials)

    print("Best value:", study.best_value)
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")



if __name__ == "__main__":
    main()
