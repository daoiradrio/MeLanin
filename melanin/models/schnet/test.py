import argparse
import os
import random

import numpy as np
import schnetpack as spk
import torch
import torch.nn as nn
import torchmetrics
from ase import Atoms
from omegaconf import OmegaConf

from melanin.data.utils import (
    prepare_aimd_database,
    prepare_mix_database,
    prepare_mix_tetramer_database,
    prepare_test_database
)



RANDOM_SEED = 42

np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
torch.cuda.manual_seed_all(RANDOM_SEED)
random.seed(RANDOM_SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False



def _prepare_atomrefs_and_db(cfg):
    if cfg.data.dataset == "mix":
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64,
            )
        )
        if not os.path.exists(f"{cfg.data.dataset}.db"):
            prepare_mix_database(cfg.data.dataset)
    elif cfg.data.dataset == "mix_tetramer":
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64,
            )
        )
        if not os.path.exists(f"{cfg.data.dataset}.db"):
            prepare_mix_tetramer_database(
                cfg.data.dataset,
                mix_min_root=os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN"),
            )
    elif cfg.data.dataset == "pc9" or cfg.data.dataset == "oe62l":
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(os.getenv("HOME"), "MeLanin/assets/MIX_MIN/atomrefs.dat"),
                usecols=(1,),
                dtype=np.float64,
            )
        )
        if not os.path.exists(f"{cfg.data.dataset}.db"):
            prepare_test_database(
                cfg.data.dataset,
                mix_min_root=os.path.join(os.getenv("HOME"), "MeLanin/assets/EXTRAPOLATION"),
            )
    else:
        atomrefs = torch.from_numpy(
            np.loadtxt(
                os.path.join(
                    os.getenv("HOME"), "MeLanin/assets/single_atom_energies/atomrefs.dat"
                ),
                usecols=(1,),
                dtype=np.float64,
            )
        )
        if not os.path.exists(f"{cfg.data.dataset}.db"):
            prepare_aimd_database(cfg.data.dataset)

    return atomrefs



def _build_task(cfg, atomrefs):
    pred_energy = spk.atomistic.Atomwise(
        output_key="energy", n_in=cfg.model.num_feats, aggregation_mode="sum"
    )
    pred_forces = spk.atomistic.Forces(
        calc_forces=True, energy_key="energy", force_key="forces", calc_stress=False
    )

    schnet = spk.representation.SchNet(
        n_atom_basis=cfg.model.num_feats,
        n_interactions=cfg.model.num_interact,
        shared_interactions=False,
        radial_basis=spk.nn.GaussianRBF(n_rbf=cfg.model.num_rbf, cutoff=cfg.model.cutoff),
        cutoff_fn=spk.nn.CosineCutoff(cfg.model.cutoff),
        activation=torch.nn.SiLU(),
        n_filters=3,
        nuclear_embedding=nn.Embedding(11, cfg.model.num_feats),
    )

    model = spk.model.NeuralNetworkPotential(
        representation=schnet,
        input_modules=[spk.atomistic.PairwiseDistances()],
        output_modules=[pred_energy, pred_forces],
        postprocessors=[
            spk.transform.CastTo64(),
            spk.transform.AddOffsets("energy", atomrefs=atomrefs),
        ],
    )

    output_energy = spk.task.ModelOutput(
        name="energy",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=0.1,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )
    output_forces = spk.task.ModelOutput(
        name="forces",
        loss_fn=torch.nn.MSELoss(),
        loss_weight=1.0,
        metrics={"MAE": torchmetrics.MeanAbsoluteError()},
    )

    return spk.AtomisticTask(
        model=model,
        outputs=[output_energy, output_forces],
        optimizer_cls=torch.optim.AdamW,
        optimizer_args={"lr": cfg.training.lr, "weight_decay": cfg.training.weight_decay},
        scheduler_cls=torch.optim.lr_scheduler.CosineAnnealingLR,
        scheduler_args={
            "T_max": cfg.training.num_epochs - cfg.training.num_warmup_epochs,
            "eta_min": cfg.training.eta_min,
        },
        warmup_steps=cfg.data.num_train * cfg.training.num_warmup_epochs / cfg.training.batch_size,
    )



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
        "--output",
        default=None,
        help="Output file for test MAE. Defaults to <checkpoint_dir>/test_mae.dat.",
    )
    return parser.parse_args()



def main():
    args = parse_args()
    cfg = OmegaConf.load(args.config)

    atomrefs = _prepare_atomrefs_and_db(cfg)

    melanin_data = spk.data.AtomsDataModule(
        datapath=os.path.join(os.getcwd(), f"{cfg.data.dataset}.db"),
        batch_size=cfg.training.batch_size,
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        distance_unit="Ang",
        transforms=[
            spk.transform.ASENeighborList(cutoff=cfg.model.cutoff),
            spk.transform.RemoveOffsets("energy", remove_atomrefs=True, atomrefs=atomrefs),
            spk.transform.CastTo32(),
        ],
        num_workers=4 if cfg.training.device == "cuda" else 0,
        pin_memory=True if cfg.training.device == "cuda" else False,
    )
    melanin_data.prepare_data()
    melanin_data.setup()

    task_template = _build_task(cfg, atomrefs)
    default_ckpt = os.path.join(os.getcwd(), cfg.training.log_dir, "best_model.ckpt")
    ckpt_path = args.checkpoint if args.checkpoint is not None else default_ckpt
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    # Support different checkpoint formats:
    # 1) Lightning checkpoint dict with "state_dict"
    # 2) raw model state_dict
    # 3) serialized NeuralNetworkPotential module
    ckpt_obj = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    if isinstance(ckpt_obj, dict) and "state_dict" in ckpt_obj:
        task = spk.AtomisticTask.load_from_checkpoint(
            checkpoint_path=ckpt_path,
            weights_only=False,
            model=task_template.model,
            outputs=task_template.outputs,
            optimizer_cls=torch.optim.AdamW,
            optimizer_args={"lr": cfg.training.lr, "weight_decay": cfg.training.weight_decay},
            scheduler_cls=torch.optim.lr_scheduler.CosineAnnealingLR,
            scheduler_args={
                "T_max": cfg.training.num_epochs - cfg.training.num_warmup_epochs,
                "eta_min": cfg.training.eta_min,
            },
            warmup_steps=cfg.data.num_train * cfg.training.num_warmup_epochs / cfg.training.batch_size,
        )
        model = task.model
    elif isinstance(ckpt_obj, dict):
        model = task_template.model
        model.load_state_dict(ckpt_obj)
    elif isinstance(ckpt_obj, torch.nn.Module):
        model = ckpt_obj
    else:
        raise TypeError(
            f"Unsupported checkpoint object type: {type(ckpt_obj)} from {ckpt_path}"
        )
    model.eval()

    converter = spk.interfaces.AtomsConverter(
        neighbor_list=spk.transform.ASENeighborList(cutoff=cfg.model.cutoff),
        dtype=torch.float32,
    )

    abs_errs_energy = []
    abs_errs_forces = []
    for i in range(cfg.data.num_test):
        sample = melanin_data.test_dataset[i]
        energy_true = sample["energy"].item()
        forces_true = sample["forces"].numpy()
        atoms = Atoms(
            numbers=sample["_atomic_numbers"].numpy(),
            positions=sample["_positions"].numpy(),
        )
        inputs = converter(atoms)
        out = model(inputs)
        energy_pred = out["energy"].item()
        forces_pred = out["forces"].detach().cpu().numpy()
        abs_errs_energy.append(np.abs(energy_true - energy_pred).item())
        abs_errs_forces.append(np.abs(forces_true - forces_pred).mean().item())

    test_energy_mae = float(np.mean(abs_errs_energy))
    test_forces_mae = float(np.mean(abs_errs_forces))
    output_path = (
        args.output
        if args.output is not None
        else os.path.join(os.path.dirname(os.path.abspath(ckpt_path)), "test_mae.dat")
    )
    with open(output_path, "w") as f:
        print(f"energy_mae {test_energy_mae:.6f}", file=f)
        print(f"forces_mae {test_forces_mae:.6f}", file=f)
    print(f"Test energy MAE: {test_energy_mae:.6f}")
    print(f"Test forces MAE: {test_forces_mae:.6f}")
    print(f"Wrote: {output_path}")



if __name__ == "__main__":
    main()
