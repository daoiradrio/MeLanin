import os
import sys
import shutil
import numpy as np

import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()

import torch
from torch.utils.data import DataLoader

from omegaconf import OmegaConf
from melanin.data.dataset import MelaninDatamodule
from melanin.models.physnet.neural_network.NeuralNetwork import NeuralNetwork
from melanin.models.physnet.neural_network.activation_fn import shifted_softplus
from melanin.models.physnet.training.Trainer import Trainer
from melanin.data.utils import calc_loss_weights_visnet

from math import ceil
from tqdm import tqdm



tf.set_random_seed(42)
np.random.seed(42)



def build_pair_indices(Z_np, batch_seg_np, N_np, batch_size):
    """Build all-pairs interaction indices (idx_i, idx_j) for a batch.
    
    For each molecule in the batch, constructs all N*(N-1) pairwise indices
    (excluding self-interactions), matching the DataContainer convention.
    
    Args:
        Z_np: atomic numbers, shape [N_total]
        batch_seg_np: batch segment indices, shape [N_total]
        N_np: number of atoms per molecule, shape [batch_size]
        batch_size: number of molecules in batch
        
    Returns:
        idx_i, idx_j as numpy int32 arrays
    """
    idx_i_list = []
    idx_j_list = []
    offset = 0
    for b in range(batch_size):
        n = int(N_np[b])
        for i in range(n):
            for j in range(n):
                if i != j:
                    idx_i_list.append(offset + i)
                    idx_j_list.append(offset + j)
        offset += n
    return np.array(idx_i_list, dtype=np.int32), np.array(idx_j_list, dtype=np.int32)



def main():
    cfg = OmegaConf.load(os.path.join(os.getcwd(), "config.yaml"))

    # -------------------------------------------------------------------------
    # Data loading (same as VisNet train.py, using MelaninDatamodule)
    # -------------------------------------------------------------------------
    data_module = MelaninDatamodule(
        num_train=cfg.data.num_train,
        num_val=cfg.data.num_val,
        num_test=cfg.data.num_test,
        dataset=cfg.data.dataset,
        data_path=cfg.data.data_path
    )

    train_dataloader = DataLoader(
        data_module.train_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )
    val_dataloader = DataLoader(
        data_module.val_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )
    test_dataloader = DataLoader(
        data_module.test_dataset,
        batch_size=cfg.training.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=data_module.collate_fn,
        drop_last=True
    )

    energy_weight, force_weight = calc_loss_weights_visnet(data_module.train_dataset)

    # -------------------------------------------------------------------------
    # Build TF1 computation graph
    # -------------------------------------------------------------------------

    # Placeholders
    Z_ph        = tf.placeholder(tf.int32,   shape=[None],    name="Z")
    R_ph        = tf.placeholder(tf.float32, shape=[None, 3], name="R")
    idx_i_ph    = tf.placeholder(tf.int32,   shape=[None],    name="idx_i")
    idx_j_ph    = tf.placeholder(tf.int32,   shape=[None],    name="idx_j")
    batch_seg_ph = tf.placeholder(tf.int32,  shape=[None],    name="batch_seg")
    Eref_ph     = tf.placeholder(tf.float32, shape=[None],    name="Eref")
    Fref_ph     = tf.placeholder(tf.float32, shape=[None, 3], name="Fref")
    Qref_ph     = tf.placeholder(tf.float32, shape=[None],    name="Qref")      # total charge per molecule
    Qaref_ph    = tf.placeholder(tf.float32, shape=[None],    name="Qaref")      # atomic partial charges
    N_ph        = tf.placeholder(tf.float32, shape=[None],    name="N_per_mol")  # atoms per molecule (float for division)

    # Create PhysNet neural network
    nn = NeuralNetwork(
        F=cfg.model.num_features,
        K=cfg.model.num_basis,
        sr_cut=cfg.model.cutoff,
        num_blocks=cfg.model.num_blocks,
        num_residual_atomic=cfg.model.num_residual_atomic,
        num_residual_interaction=cfg.model.num_residual_interaction,
        num_residual_output=cfg.model.num_residual_output,
        use_electrostatic=cfg.model.use_electrostatic,
        use_dispersion=cfg.model.use_dispersion,
        s6=cfg.model.grimme_s6,
        s8=cfg.model.grimme_s8,
        a1=cfg.model.grimme_a1,
        a2=cfg.model.grimme_a2,
        activation_fn=shifted_softplus,
        seed=None,
        scope="neural_network"
    )

    # Forward pass: compute atomic properties
    Ea, Qa, Dij, nhloss = nn.atomic_properties(Z_ph, R_ph, idx_i_ph, idx_j_ph)

    # Compute energy and forces from atomic properties
    energy, forces = nn.energy_and_forces_from_atomic_properties(
        Ea, Qa, Dij, Z_ph, R_ph, idx_i_ph, idx_j_ph, Qref_ph, batch_seg_ph
    )

    # Compute predicted total charge per molecule (sum of unscaled atomic charges)
    Qtot_pred = tf.segment_sum(Qa, batch_seg_ph)

    # Compute scaled charges (for atomic charge loss comparison)
    Qa_scaled = nn.scaled_charges(Z_ph, Qa, Qref_ph, batch_seg_ph)

    # -------------------------------------------------------------------------
    # Loss computation
    # -------------------------------------------------------------------------
    with tf.name_scope("loss"):
        # Energy loss: MSE(E_pred, E_ref) (used as training loss contribution)
        energy_mse = tf.reduce_mean((energy - Eref_ph) ** 2)
        energy_mae = tf.reduce_mean(tf.abs(energy - Eref_ph))

        # Force loss: per-atom MSE normalized by number of atoms per molecule
        # (same approach as VisNet train.py)
        F_diff = (forces - Fref_ph) ** 2
        F_sample_mse = tf.reduce_mean(F_diff, axis=-1)  # mean over xyz
        F_batch_mse = tf.math.unsorted_segment_sum(
            F_sample_mse, batch_seg_ph,
            num_segments=cfg.training.batch_size
        )
        force_mse = tf.reduce_mean(F_batch_mse / N_ph)
        force_mae = tf.reduce_mean(tf.abs(forces - Fref_ph))

        # Total charge loss: MAE(Q_tot_pred, Q_ref)
        charge_mae = tf.reduce_mean(tf.abs(Qtot_pred - Qref_ph))
        charge_mse = tf.reduce_mean((Qtot_pred - Qref_ph) ** 2)

        # Atomic partial charge loss: MAE(Qa_pred, Qa_ref)
        atomic_charge_mae = tf.reduce_mean(tf.abs(Qa - Qaref_ph))
        atomic_charge_mse = tf.reduce_mean((Qa - Qaref_ph) ** 2)

        # L2 regularization loss
        l2loss = tf.reduce_mean(tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES)) \
                 if tf.get_collection(tf.GraphKeys.REGULARIZATION_LOSSES) \
                 else tf.constant(0.0)

        # Total loss
        '''
        total_loss = (
            energy_mse
            + cfg.training.force_weight * force_mse
            + cfg.training.charge_weight * (charge_mae + atomic_charge_mae)
            + cfg.training.nhlambda * nhloss
            + cfg.training.l2lambda * l2loss
        )
        '''
        total_loss = (
            energy_mse
            + cfg.training.force_weight * force_mse
            + cfg.training.charge_weight * (charge_mae + atomic_charge_mae)
            + cfg.training.nhlambda * nhloss
            + cfg.training.l2lambda * l2loss
        )

    # -------------------------------------------------------------------------
    # Optimizer with EMA (using the existing Trainer infrastructure)
    # -------------------------------------------------------------------------
    # We use a simple AdamOptimizer with manual learning rate scheduling
    # instead of the Trainer class so we can mirror VisNet's warmup + cosine decay.
    # However, we keep EMA and gradient clipping from the original PhysNet design.
    
    global_step = tf.Variable(0, name="global_step", trainable=False, dtype=tf.int32)
    
    # Learning rate schedule: linear warmup then cosine annealing
    epoch_ph = tf.placeholder(tf.float32, shape=[], name="epoch")
    warmup_epochs = float(cfg.training.num_warmup_epochs)
    total_epochs = float(cfg.training.num_epochs)
    lr_start = float(cfg.training.lr_start)
    lr_max_val = float(cfg.training.lr_max)
    eta_min = float(cfg.training.eta_min)

    # Warmup: linearly interpolate from lr_start to lr_max
    warmup_lr = lr_start + (lr_max_val - lr_start) * (epoch_ph / warmup_epochs)
    # Cosine decay: from lr_max to eta_min
    cosine_progress = (epoch_ph - warmup_epochs) / (total_epochs - warmup_epochs)
    cosine_lr = eta_min + 0.5 * (lr_max_val - eta_min) * (1.0 + tf.cos(np.pi * cosine_progress))
    learning_rate = tf.where(epoch_ph < warmup_epochs, warmup_lr, cosine_lr)

    optimizer = tf.train.AdamOptimizer(learning_rate=learning_rate)

    # Gradient clipping
    gradients, variables = zip(*optimizer.compute_gradients(total_loss))
    gradients, _ = tf.clip_by_global_norm(gradients, cfg.training.max_norm)
    train_op = optimizer.apply_gradients(
        zip(gradients, variables), global_step=global_step
    )

    # Exponential Moving Average
    ema = tf.train.ExponentialMovingAverage(cfg.training.ema_decay, global_step)
    model_vars = tf.get_collection(tf.GraphKeys.TRAINABLE_VARIABLES)
    ema_op = ema.apply(model_vars)

    # Combine train_op and ema_op
    with tf.control_dependencies([train_op, ema_op]):
        train_step = tf.no_op(name="train_step")

    # EMA variable backup/restore ops (for evaluation)
    with tf.variable_scope("backup_variables"):
        backup_vars = [
            tf.get_variable(
                var.op.name, dtype=var.value().dtype,
                trainable=False, initializer=var.initialized_value()
            )
            for var in model_vars
        ]
    save_backups_op = tf.group(
        *(tf.assign(bck, var.read_value()) for var, bck in zip(model_vars, backup_vars))
    )
    load_ema_op = tf.group(
        *(tf.assign(var, ema.average(var).read_value()) for var in model_vars)
    )
    restore_backups_op = tf.group(
        *(tf.assign(var, bck.read_value()) for var, bck in zip(model_vars, backup_vars))
    )

    # Saver
    saver = tf.train.Saver(max_to_keep=50)

    # -------------------------------------------------------------------------
    # Checkpoint directory
    # -------------------------------------------------------------------------
    chkpt_dir = os.path.join(os.getcwd(), cfg.training.log_dir)
    if not os.path.exists(chkpt_dir):
        os.makedirs(chkpt_dir)

    shutil.copyfile(
        src=os.path.join(os.getcwd(), "config.yaml"),
        dst=os.path.join(chkpt_dir, "config.yaml")
    )
    with open(os.path.join(chkpt_dir, "metrics.csv"), "w") as f:
        print(
            "epoch,train_mse,train_mae,train_force_mae,train_charge_mae,train_atomic_charge_mae,"
            "val_mse,val_mae,val_force_mae,val_charge_mae,val_atomic_charge_mae,lr",
            file=f
        )

    # Print total trainable parameters
    total_parameters = np.sum([
        np.prod(v.get_shape().as_list()) for v in tf.trainable_variables()
    ])
    print()
    print(f"Number of trainable parameters: {total_parameters:,}")
    print()

    # -------------------------------------------------------------------------
    # Training loop
    # -------------------------------------------------------------------------
    num_train_batches = ceil(cfg.data.num_train / cfg.training.batch_size)
    num_val_batches = ceil(cfg.data.num_val / cfg.training.batch_size)
    min_val_mae = 1e10

    with tf.Session() as sess:
        sess.run(tf.global_variables_initializer())

        for epoch in range(cfg.training.num_epochs):
            # --- Training ---
            train_mse_avg = 0.0
            train_mae_avg = 0.0
            train_force_mae_avg = 0.0
            train_charge_mae_avg = 0.0
            train_atomic_charge_mae_avg = 0.0

            for i, (data, N, E, F, Q, Qa) in tqdm(
                enumerate(train_dataloader), total=num_train_batches, leave=False
            ):
                # Convert PyTorch tensors to NumPy
                Z_np = data["z"].numpy().astype(np.int32)
                R_np = data["pos"].numpy().astype(np.float32)
                batch_seg_np = data["batch"].numpy().astype(np.int32)
                N_np = N.numpy().astype(np.float32)
                E_np = E.numpy().astype(np.float32).flatten()
                F_np = F.numpy().astype(np.float32)
                Q_np = Q.numpy().astype(np.float32).flatten()
                Qa_np = Qa.numpy().astype(np.float32)

                curr_batch_size = len(E_np)
                idx_i_np, idx_j_np = build_pair_indices(
                    Z_np, batch_seg_np, N_np.astype(int), curr_batch_size
                )

                feed = {
                    Z_ph: Z_np,
                    R_ph: R_np,
                    idx_i_ph: idx_i_np,
                    idx_j_ph: idx_j_np,
                    batch_seg_ph: batch_seg_np,
                    Eref_ph: E_np,
                    Fref_ph: F_np,
                    Qref_ph: Q_np,
                    Qaref_ph: Qa_np,
                    N_ph: N_np,
                    epoch_ph: float(epoch),
                    nn.keep_prob: cfg.training.keep_prob,
                }

                _, loss_val, e_mae_val, f_mae_val, q_mae_val, qa_mae_val = sess.run(
                    [train_step, total_loss, energy_mae, force_mae, charge_mae, atomic_charge_mae],
                    feed_dict=feed
                )

                # Running averages
                train_mse_avg += (loss_val - train_mse_avg) / (i + 1)
                train_mae_avg += (e_mae_val - train_mae_avg) / (i + 1)
                train_force_mae_avg += (f_mae_val - train_force_mae_avg) / (i + 1)
                train_charge_mae_avg += (q_mae_val - train_charge_mae_avg) / (i + 1)
                train_atomic_charge_mae_avg += (qa_mae_val - train_atomic_charge_mae_avg) / (i + 1)

            # --- Validation (with EMA variables) ---
            sess.run(save_backups_op)
            sess.run(load_ema_op)

            val_mse_avg = 0.0
            val_mae_avg = 0.0
            val_force_mae_avg = 0.0
            val_charge_mae_avg = 0.0
            val_atomic_charge_mae_avg = 0.0

            for i, (data, N, E, F, Q, Qa) in tqdm(
                enumerate(val_dataloader), total=num_val_batches, leave=False
            ):
                Z_np = data["z"].numpy().astype(np.int32)
                R_np = data["pos"].numpy().astype(np.float32)
                batch_seg_np = data["batch"].numpy().astype(np.int32)
                N_np = N.numpy().astype(np.float32)
                E_np = E.numpy().astype(np.float32).flatten()
                F_np = F.numpy().astype(np.float32)
                Q_np = Q.numpy().astype(np.float32).flatten()
                Qa_np = Qa.numpy().astype(np.float32)

                curr_batch_size = len(E_np)
                idx_i_np, idx_j_np = build_pair_indices(
                    Z_np, batch_seg_np, N_np.astype(int), curr_batch_size
                )

                feed = {
                    Z_ph: Z_np,
                    R_ph: R_np,
                    idx_i_ph: idx_i_np,
                    idx_j_ph: idx_j_np,
                    batch_seg_ph: batch_seg_np,
                    Eref_ph: E_np,
                    Fref_ph: F_np,
                    Qref_ph: Q_np,
                    Qaref_ph: Qa_np,
                    N_ph: N_np,
                    epoch_ph: float(epoch),
                }

                loss_val, e_mae_val, f_mae_val, q_mae_val, qa_mae_val = sess.run(
                    [total_loss, energy_mae, force_mae, charge_mae, atomic_charge_mae],
                    feed_dict=feed
                )

                val_mse_avg += (loss_val - val_mse_avg) / (i + 1)
                val_mae_avg += (e_mae_val - val_mae_avg) / (i + 1)
                val_force_mae_avg += (f_mae_val - val_force_mae_avg) / (i + 1)
                val_charge_mae_avg += (q_mae_val - val_charge_mae_avg) / (i + 1)
                val_atomic_charge_mae_avg += (qa_mae_val - val_atomic_charge_mae_avg) / (i + 1)

            # Restore non-EMA variables
            sess.run(restore_backups_op)

            # Checkpointing
            if val_mae_avg < min_val_mae:
                saver.save(sess, os.path.join(chkpt_dir, "best_model.ckpt"), global_step=epoch + 1)
                min_val_mae = val_mae_avg
            if (epoch + 1) % 5 == 0:
                saver.save(sess, os.path.join(chkpt_dir, f"model_{epoch + 1}_epochs.ckpt"), global_step=epoch + 1)

            # Get current learning rate
            current_lr = sess.run(learning_rate, feed_dict={epoch_ph: float(epoch)})

            # Print progress
            print(
                f"Epoch {epoch + 1:3d}: "
                #f"loss={train_mse_avg:10.5f}  "
                f"E_mae={train_mae_avg:10.5f}  "
                f"F_mae={train_force_mae_avg:10.5f}  "
                #f"Q_mae={train_charge_mae_avg:10.5f}  "
                #f"Qa_mae={train_atomic_charge_mae_avg:10.5f}  "
                #f"val_loss={val_mse_avg:10.5f}  "
                f"val_E_mae={val_mae_avg:10.5f}  "
                f"val_F_mae={val_force_mae_avg:10.5f}  "
                #f"val_Q_mae={val_charge_mae_avg:10.5f}  "
                #f"val_Qa_mae={val_atomic_charge_mae_avg:10.5f}  "
                #f"lr={current_lr:15.8f}"
            )

            # Write metrics
            with open(os.path.join(chkpt_dir, "metrics.csv"), "a") as f:
                print(
                    f"{epoch+1},"
                    f"{train_mse_avg:.8f},{train_mae_avg:.8f},{train_force_mae_avg:.8f},"
                    f"{train_charge_mae_avg:.8f},{train_atomic_charge_mae_avg:.8f},"
                    f"{val_mse_avg:.8f},{val_mae_avg:.8f},{val_force_mae_avg:.8f},"
                    f"{val_charge_mae_avg:.8f},{val_atomic_charge_mae_avg:.8f},"
                    f"{current_lr:.8f}",
                    file=f
                )

        # ---------------------------------------------------------------------
        # Test evaluation (with EMA variables)
        # ---------------------------------------------------------------------
        sess.run(save_backups_op)
        sess.run(load_ema_op)

        num_test_batches = ceil(cfg.data.num_test / cfg.training.batch_size)
        test_mse_avg = 0.0
        test_mae_avg = 0.0
        test_force_mae_avg = 0.0
        test_charge_mae_avg = 0.0
        test_atomic_charge_mae_avg = 0.0

        for i, (data, N, E, F, Q, Qa) in tqdm(
            enumerate(test_dataloader), total=num_test_batches, leave=False
        ):
            Z_np = data["z"].numpy().astype(np.int32)
            R_np = data["pos"].numpy().astype(np.float32)
            batch_seg_np = data["batch"].numpy().astype(np.int32)
            N_np = N.numpy().astype(np.float32)
            E_np = E.numpy().astype(np.float32).flatten()
            F_np = F.numpy().astype(np.float32)
            Q_np = Q.numpy().astype(np.float32).flatten()
            Qa_np = Qa.numpy().astype(np.float32)

            curr_batch_size = len(E_np)
            idx_i_np, idx_j_np = build_pair_indices(
                Z_np, batch_seg_np, N_np.astype(int), curr_batch_size
            )

            feed = {
                Z_ph: Z_np,
                R_ph: R_np,
                idx_i_ph: idx_i_np,
                idx_j_ph: idx_j_np,
                batch_seg_ph: batch_seg_np,
                Eref_ph: E_np,
                Fref_ph: F_np,
                Qref_ph: Q_np,
                Qaref_ph: Qa_np,
                N_ph: N_np,
                epoch_ph: float(cfg.training.num_epochs - 1),
            }

            loss_val, e_mae_val, f_mae_val, q_mae_val, qa_mae_val = sess.run(
                [total_loss, energy_mae, force_mae, charge_mae, atomic_charge_mae],
                feed_dict=feed
            )

            test_mse_avg += (loss_val - test_mse_avg) / (i + 1)
            test_mae_avg += (e_mae_val - test_mae_avg) / (i + 1)
            test_force_mae_avg += (f_mae_val - test_force_mae_avg) / (i + 1)
            test_charge_mae_avg += (q_mae_val - test_charge_mae_avg) / (i + 1)
            test_atomic_charge_mae_avg += (qa_mae_val - test_atomic_charge_mae_avg) / (i + 1)

        sess.run(restore_backups_op)

        print()
        print(
            f"Test: loss={test_mse_avg:10.5f}  "
            f"E_mae={test_mae_avg:10.5f}  "
            f"F_mae={test_force_mae_avg:10.5f}  "
            f"Q_mae={test_charge_mae_avg:10.5f}  "
            f"Qa_mae={test_atomic_charge_mae_avg:10.5f}"
        )



if __name__ == "__main__":
    main()
