import argparse
import os
import random

import numpy as np
import optuna
import tensorflow.compat.v1 as tf
import torch

from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from tqdm import tqdm

from melanin.data.dataset import MelaninDatamodule
from melanin.data.utils import calc_loss_weights_physnet
from melanin.models.physnet.neural_network.NeuralNetwork import NeuralNetwork
from melanin.models.physnet.neural_network.activation_fn import shifted_softplus
from melanin.models.physnet.training.Trainer import Trainer



tf.disable_v2_behavior()



def _parse_cli_config(path):
    cfg_dict = {}
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if not line.startswith("--") or "=" not in line:
                continue
            key, value = line[2:].split("=", 1)
            key = key.strip()
            value = value.strip()

            if value.lower() in {"true", "false"}:
                parsed = value.lower() == "true"
            else:
                try:
                    parsed = int(value)
                except ValueError:
                    try:
                        parsed = float(value)
                    except ValueError:
                        parsed = value

            if key == "num_valid":
                key = "num_val"

            cfg_dict[key] = parsed

    return OmegaConf.create(cfg_dict)



def build_pair_indices(num_atoms_per_mol):
    idx_i = []
    idx_j = []
    offset = 0
    for n in num_atoms_per_mol:
        n = int(n)
        for i in range(n):
            for j in range(n):
                if i != j:
                    idx_i.append(offset + i)
                    idx_j.append(offset + j)
        offset += n
    return np.asarray(idx_i, dtype=np.int32), np.asarray(idx_j, dtype=np.int32)



def estimate_energy_scale(train_dataset):
    energy_per_atom = []
    for i in range(len(train_dataset)):
        n, _, _, energy, _, _, _ = train_dataset[i]
        energy_per_atom.append((energy / n).item())
    epa = np.asarray(energy_per_atom, dtype=np.float32)
    mean = float(np.mean(epa))
    std = float(np.std(epa))
    if std < 1e-8:
        std = 1.0
    return mean, std



def suggest_hparams(cfg, trial):
    cfg.batch_size = trial.suggest_categorical("batch_size", [16, 32, 64])
    cfg.learning_rate = trial.suggest_float("learning_rate", low=3e-4, high=1e-3, log=True)
    cfg.ema_decay = trial.suggest_float("ema_decay", low=0.99, high=0.9999, log=True)
    cfg.l2lambda = trial.suggest_float("l2lambda", low=1e-6, high=1e-2, log=True)
    cfg.nhlambda = trial.suggest_float("nhlambda", low=1e-6, high=1e-2, log=True)
    cfg.decay_steps = trial.suggest_categorical("decay_steps", [500, 1000, 2000, 5000])
    cfg.decay_rate = trial.suggest_float("decay_rate", low=0.66, high=0.99)
    cfg.num_features = trial.suggest_categorical("num_features", [32, 64, 128])
    cfg.num_basis = trial.suggest_categorical("num_basis", [16, 24, 32])
    cfg.num_blocks = trial.suggest_categorical("num_blocks", [2, 3, 4])
    cfg.num_residual_atomic = trial.suggest_categorical("num_residual_atomic", [1, 2, 3])
    cfg.num_residual_interaction = trial.suggest_categorical("num_residual_interaction", [1, 2, 3])
    cfg.num_residual_output = trial.suggest_categorical("num_residual_output", [1, 2, 3])
    cfg.cutoff = trial.suggest_categorical("cutoff", [2.5, 5.0, 7.5])



def train_and_eval(cfg, trial, data_module, energy_weight, force_weight, atomic_charge_weight):
    tf.reset_default_graph()

    train_loader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )
    val_loader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=data_module.collate_fn,
        drop_last=True,
    )

    e_shift, e_scale = estimate_energy_scale(data_module.train_dataset)

    z_ph = tf.placeholder(tf.int32, shape=[None], name="Z")
    r_ph = tf.placeholder(tf.float32, shape=[None, 3], name="R")
    idx_i_ph = tf.placeholder(tf.int32, shape=[None], name="idx_i")
    idx_j_ph = tf.placeholder(tf.int32, shape=[None], name="idx_j")
    batch_seg_ph = tf.placeholder(tf.int32, shape=[None], name="batch_seg")
    eref_ph = tf.placeholder(tf.float32, shape=[None], name="Eref")
    fref_ph = tf.placeholder(tf.float32, shape=[None, 3], name="Fref")
    qref_ph = tf.placeholder(tf.float32, shape=[None], name="Qref")
    qaref_ph = tf.placeholder(tf.float32, shape=[None], name="Qaref")

    nn = NeuralNetwork(
        F=cfg.num_features,
        K=cfg.num_basis,
        sr_cut=cfg.cutoff,
        num_blocks=cfg.num_blocks,
        num_residual_atomic=cfg.num_residual_atomic,
        num_residual_interaction=cfg.num_residual_interaction,
        num_residual_output=cfg.num_residual_output,
        use_electrostatic=bool(cfg.use_electrostatic),
        use_dispersion=bool(cfg.use_dispersion),
        s6=cfg.grimme_s6,
        s8=cfg.grimme_s8,
        a1=cfg.grimme_a1,
        a2=cfg.grimme_a2,
        Eshift=e_shift,
        Escale=e_scale,
        activation_fn=shifted_softplus,
        seed=None,
        scope="neural_network",
    )

    ea, qa, dij, nhloss = nn.atomic_properties(z_ph, r_ph, idx_i_ph, idx_j_ph)
    energy_pred, forces_pred = nn.energy_and_forces_from_atomic_properties(
        ea, qa, dij, z_ph, r_ph, idx_i_ph, idx_j_ph, qref_ph, batch_seg_ph
    )
    qtot_pred = tf.segment_sum(qa, batch_seg_ph)

    def calculate_errors(val1, val2):
        delta = tf.abs(val1 - val2)
        mse = tf.reduce_mean(delta ** 2)
        mae = tf.reduce_mean(delta)
        loss = mae
        return loss, mse, mae

    eloss, _, emae = calculate_errors(eref_ph, energy_pred)
    floss, _, fmae = calculate_errors(fref_ph, forces_pred)
    qloss, _, qmae = calculate_errors(qref_ph, qtot_pred)
    qaloss, _, qamae = calculate_errors(qaref_ph, qa)

    train_charge_loss = qaloss
    val_charge_loss = qaloss

    reg_losses = tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)
    if reg_losses:
        l2loss = tf.reduce_mean(reg_losses)
    else:
        l2loss = tf.constant(0.0, dtype=tf.float32)

    loss = (
        energy_weight * eloss
        + force_weight * floss
        + atomic_charge_weight * train_charge_loss
        + cfg.nhlambda * nhloss
        + cfg.l2lambda * l2loss
    )
    val_loss = (
        energy_weight * eloss
        + force_weight * floss
        + atomic_charge_weight * val_charge_loss
        + cfg.nhlambda * nhloss
        + cfg.l2lambda * l2loss
    )

    trainer = Trainer(
        learning_rate=cfg.learning_rate,
        decay_steps=cfg.decay_steps,
        decay_rate=cfg.decay_rate,
        scope="trainer",
    )

    with tf.name_scope("trainer_ops"):
        train_op = trainer.build_train_op(loss, cfg.ema_decay, cfg.max_norm)
        save_backups_op = trainer.save_variable_backups()
        load_ema_op = trainer.load_averaged_variables()
        restore_backups_op = trainer.restore_variable_backups()

    min_val_loss = float("inf")

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())
        for epoch in range(cfg.num_epochs):
            for data, n, e, f, q, qa_ref in tqdm(train_loader, leave=False):
                z_np = data["z"].numpy().astype(np.int32)
                r_np = data["pos"].numpy().astype(np.float32)
                batch_seg_np = data["batch"].numpy().astype(np.int32)
                e_np = e.numpy().astype(np.float32).reshape(-1)
                f_np = f.numpy().astype(np.float32)
                q_np = q.numpy().astype(np.float32).reshape(-1)
                qa_np = qa_ref.numpy().astype(np.float32).reshape(-1)
                idx_i_np, idx_j_np = build_pair_indices(n.numpy().reshape(-1))

                feed = {
                    z_ph: z_np,
                    r_ph: r_np,
                    idx_i_ph: idx_i_np,
                    idx_j_ph: idx_j_np,
                    batch_seg_ph: batch_seg_np,
                    eref_ph: e_np,
                    fref_ph: f_np,
                    qref_ph: q_np,
                    qaref_ph: qa_np,
                    nn.keep_prob: cfg.keep_prob,
                }
                sess.run(train_op, feed_dict=feed)

            sess.run(save_backups_op)
            sess.run(load_ema_op)

            epoch_val_loss = 0.0
            epoch_val_emae = 0.0
            num_val = 0
            for data, n, e, f, q, qa_ref in tqdm(val_loader, leave=False):
                z_np = data["z"].numpy().astype(np.int32)
                r_np = data["pos"].numpy().astype(np.float32)
                batch_seg_np = data["batch"].numpy().astype(np.int32)
                e_np = e.numpy().astype(np.float32).reshape(-1)
                f_np = f.numpy().astype(np.float32)
                q_np = q.numpy().astype(np.float32).reshape(-1)
                qa_np = qa_ref.numpy().astype(np.float32).reshape(-1)
                idx_i_np, idx_j_np = build_pair_indices(n.numpy().reshape(-1))

                feed = {
                    z_ph: z_np,
                    r_ph: r_np,
                    idx_i_ph: idx_i_np,
                    idx_j_ph: idx_j_np,
                    batch_seg_ph: batch_seg_np,
                    eref_ph: e_np,
                    fref_ph: f_np,
                    qref_ph: q_np,
                    qaref_ph: qa_np,
                    nn.keep_prob: 1.0,
                }
                vloss, vemae = sess.run([val_loss, emae], feed_dict=feed)
                num_val += 1
                epoch_val_loss += (vloss - epoch_val_loss) / num_val
                epoch_val_emae += (vemae - epoch_val_emae) / num_val

            sess.run(restore_backups_op)

            if epoch_val_loss < min_val_loss:
                min_val_loss = epoch_val_loss

            trial.report(float(epoch_val_loss), step=epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

    return float(min_val_loss)



def objective(base_cfg, trial, max_epochs, data_module, energy_weight, force_weight, atomic_charge_weight):
    cfg = OmegaConf.create(OmegaConf.to_container(base_cfg, resolve=True))
    suggest_hparams(cfg, trial)
    cfg.num_epochs = max_epochs
    return train_and_eval(cfg, trial, data_module, energy_weight, force_weight, atomic_charge_weight)



def main():
    parser = argparse.ArgumentParser(description="Optuna/ASHA tuning for PhysNet (TF1).")
    parser.add_argument("--config", default="config.txt")
    parser.add_argument("--n-trials", type=int, default=6)
    parser.add_argument("--max-epochs", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    tf.set_random_seed(args.seed)

    base_cfg = _parse_cli_config(os.path.join(os.getcwd(), args.config))
    #base_cfg.learning_rate = float(base_cfg.get("learning_rate", 1e-4))
    #base_cfg.decay_steps = int(base_cfg.get("decay_steps", 1000))
    #base_cfg.decay_rate = float(base_cfg.get("decay_rate", 0.1))

    data_module = MelaninDatamodule(
        num_train=base_cfg.num_train,
        num_val=base_cfg.num_val,
        num_test=base_cfg.num_test,
        dataset=base_cfg.dataset,
        data_path=base_cfg.data_path,
    )

    energy_weight, force_weight, atomic_charge_weight = calc_loss_weights_physnet(
        data_module.train_dataset
    )

    sampler = optuna.samplers.TPESampler(seed=args.seed)
    pruner = optuna.pruners.SuccessiveHalvingPruner(
        min_resource=2,
        reduction_factor=2,
        min_early_stopping_rate=0,
    )
    study = optuna.create_study(direction="minimize", sampler=sampler, pruner=pruner)
    study.optimize(
        lambda t: objective(
            base_cfg, t, args.max_epochs, data_module, energy_weight, force_weight, atomic_charge_weight
        ),
        n_trials=args.n_trials,
    )

    print("Best value:", study.best_value)
    print("Best params:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")



if __name__ == "__main__":
    main()
