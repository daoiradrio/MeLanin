import argparse
import multiprocessing
import os
import random

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from melanin.data.dataset import (
    MelaninDatamodule,
    MixMelaninDatamodule,
    TetramerMelaninDatamodule,
    TestDatamodule
)
from melanin.models.visnet import create_model

multiprocessing.set_start_method("fork")



RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
random.seed(RANDOM_SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        default=os.path.join(os.getcwd(), "config.yaml"),
        help="Path to config.yaml used during training.",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to trained checkpoint (.ckpt). Defaults to <training.log_dir>/best_model.ckpt.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device override (e.g. cpu or cuda). Defaults to training.device from config.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Output file for test MAE. Defaults to <checkpoint_dir>/test_mae.dat.",
    )
    return parser.parse_args()



def _build_data_module(cfg):
    dataset_name = str(cfg.data.dataset).lower()
    if dataset_name == "mix":
        return MixMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path,
        )
    if dataset_name == "mix_tetramer":
        return TetramerMelaninDatamodule(
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path,
        )
    if dataset_name == "pc9" or dataset_name == "oe62l":
        return TestDatamodule(
            dataset=cfg.data.dataset,
            num_train=cfg.data.num_train,
            num_val=cfg.data.num_val,
            num_test=cfg.data.num_test,
            data_path=cfg.data.data_path,
        )
    return MelaninDatamodule(
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        dataset=cfg.data.dataset,
        data_path=cfg.data.data_path,
    )



def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    device = args.device if args.device is not None else cfg.training.device
    device = torch.device(device)

    data_module = _build_data_module(cfg)
    test_dataloader = DataLoader(
        data_module.test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=4 if device.type == "cuda" else 0,
        persistent_workers=True if device.type == "cuda" else False,
        pin_memory=True if device.type == "cuda" else False,
        collate_fn=data_module.collate_fn,
        drop_last=False,
    )

    model = create_model(cfg)
    default_ckpt = os.path.join(os.getcwd(), cfg.training.log_dir, "best_model.ckpt")
    ckpt_path = args.checkpoint if args.checkpoint is not None else default_ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    state_dict = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()

    energy_abs_err_sum = 0.0
    forces_abs_err_sum = 0.0
    num_structures = 0

    for data, N, E, F, _Q, _Qa in tqdm(test_dataloader, leave=False):
        data["z"] = data["z"].to(device)
        data["pos"] = data["pos"].to(device)
        data["batch"] = data["batch"].to(device)
        N = N.to(device)
        E = E.to(device)
        F = F.to(device)

        data["pos"].requires_grad_(True)
        E_pred, F_pred = model(data)

        batch_size = E.shape[0]
        num_structures += batch_size

        energy_abs_err_sum += torch.abs(E_pred - E).sum().item()

        f_abs_per_atom = torch.abs(F_pred - F).mean(dim=-1)
        f_abs_per_structure = torch.zeros(batch_size, device=device)
        f_abs_per_structure.index_add_(0, data["batch"], f_abs_per_atom)
        f_abs_per_structure = f_abs_per_structure / N
        forces_abs_err_sum += f_abs_per_structure.sum().item()

    test_energy_mae = energy_abs_err_sum / num_structures
    test_forces_mae = forces_abs_err_sum / num_structures

    output_path = (
        args.output
        if args.output is not None
        else os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "test_mae.dat")
    )
    with open(output_path, "w") as f:
        print(f"energy_mae {test_energy_mae:.8f}", file=f)
        print(f"forces_mae {test_forces_mae:.8f}", file=f)

    print(f"Test energy MAE: {test_energy_mae:.8f}")
    print(f"Test forces MAE: {test_forces_mae:.8f}")
    print(f"Wrote: {output_path}")



if __name__ == "__main__":
    main()
