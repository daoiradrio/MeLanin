import warnings
warnings.filterwarnings("ignore")

import os
import optax
import functools
import jax
import e3x

import jax.numpy as jnp
import orbax.checkpoint as ocp
import optax.tree_utils as otu

from optax.contrib import reduce_on_plateau
from MeLanin.models.e3x.message_passing import MessagePassing
from MeLanin.models.e3x.attention import Attention
from MeLanin.models.e3x.utils import prepare_data, prepare_batches



def mean_squared_error(energy_pred, energy_target, forces_pred, forces_target, forces_weight):
  energy_loss = jnp.mean(optax.l2_loss(energy_pred, energy_target))
  forces_loss = jnp.mean(optax.l2_loss(forces_pred, forces_target))
  return energy_loss + forces_weight * forces_loss



def mean_absolute_error(y_pred, y):
  return jnp.mean(jnp.abs(y_pred - y))



@functools.partial(jax.jit, static_argnames=("model_apply", "optimizer_update", "batch_size"))
def train_step(model_apply, params, optimizer_update, opt_state, transform_state, batch, batch_size, forces_weight):
    def loss_fn(params):
        energy_pred, forces_pred = model_apply(
            params,
            atomic_numbers=batch["atomic_numbers"],
            coords=batch["coords"],
            dst_idx=batch["dst_idx"],
            src_idx=batch["src_idx"],
            batch_segments=batch["batch_segments"],
            batch_size=batch_size
        )
        loss = mean_squared_error(
            energy_pred=energy_pred,
            energy_target=batch["energy"],
            forces_pred=forces_pred,
            forces_target=batch["forces"],
            forces_weight=forces_weight
        )
        return loss, (energy_pred, forces_pred)
    (loss, (energy_pred, forces_pred)), grad = jax.value_and_grad(loss_fn, has_aux=True)(params)
    updates, opt_state = optimizer_update(grad, opt_state, params)
    updates = otu.tree_scalar_mul(transform_state.scale, updates)
    params = optax.apply_updates(params, updates)
    energy_mae = mean_absolute_error(energy_pred, batch["energy"])
    forces_mae = mean_absolute_error(forces_pred, batch["forces"])
    return params, opt_state, loss, energy_mae, forces_mae



@functools.partial(jax.jit, static_argnames=("model_apply", "optimizer_update", "batch_size"))
def old_train_step(model_apply, params, optimizer_update, opt_state, batch, batch_size, forces_weight):
    def loss_fn(params):
        energy_pred, forces_pred = model_apply(
            params,
            atomic_numbers=batch["atomic_numbers"],
            coords=batch["coords"],
            dst_idx=batch["dst_idx"],
            src_idx=batch["src_idx"],
            batch_segments=batch["batch_segments"],
            batch_size=batch_size
        )
        loss = mean_squared_error(
            energy_pred=energy_pred,
            energy_target=batch["energy"],
            forces_pred=forces_pred,
            forces_target=batch["forces"],
            forces_weight=forces_weight
        )
        return loss, (energy_pred, forces_pred)
    (loss, (energy_pred, forces_pred)), grad = jax.value_and_grad(loss_fn, has_aux=True)(params)
    updates, opt_state = optimizer_update(grad, opt_state, params)
    params = optax.apply_updates(params, updates)
    energy_mae = mean_absolute_error(energy_pred, batch["energy"])
    forces_mae = mean_absolute_error(forces_pred, batch["forces"])
    return params, opt_state, loss, energy_mae, forces_mae



@functools.partial(jax.jit, static_argnames=("model_apply", "batch_size"))
def eval_step(model_apply, params, batch, batch_size, forces_weight):
    energy_pred, forces_pred = model_apply(
        params,
        atomic_numbers=batch["atomic_numbers"],
        coords=batch["coords"],
        dst_idx=batch["dst_idx"],
        src_idx=batch["src_idx"],
        batch_segments=batch["batch_segments"],
        batch_size=batch_size
    )
    loss = mean_squared_error(
        energy_pred=energy_pred,
        energy_target=batch["energy"],
        forces_pred=forces_pred,
        forces_target=batch["forces"],
        forces_weight=forces_weight
    )
    energy_mae = mean_absolute_error(energy_pred, batch["energy"])
    forces_mae = mean_absolute_error(forces_pred, batch["forces"])
    return loss, energy_mae, forces_mae



def train_model(key, model, train_data, valid_data, num_epochs, learning_rate, batch_size, forces_weight):
    key, init_key = jax.random.split(key)
    dst_idx, src_idx = e3x.ops.sparse_pairwise_indices(len(train_data["atomic_numbers"]))

    params = model.init(
        init_key,
        atomic_numbers=train_data["atomic_numbers"],
        coords=train_data["coords"][0],
        dst_idx=dst_idx,
        src_idx=src_idx
    )

    optimizer = optax.adamw(learning_rate, weight_decay=0.001)
    opt_state = optimizer.init(params)

    transform = reduce_on_plateau(factor=0.1, patience=2, rtol=1e-4)
    transform_state = transform.init(params)

    param_count = sum(x.size for x in jax.tree_util.tree_leaves(params))

    print()
    print(f"Number of trainable parameters: {param_count}")
    print()

    key, shuffle_key = jax.random.split(key)
    valid_batches = prepare_batches(data=valid_data, batch_size=batch_size, key=shuffle_key)

    ckpt_path = ocp.test_utils.erase_and_create_empty(os.path.join(os.getcwd(), "checkpoints"))
    ckpt_options = ocp.CheckpointManagerOptions(save_interval_steps=2, max_to_keep=1)
    ckpt_manager = ocp.CheckpointManager(ckpt_path, options=ckpt_options)

    with open(os.path.join(os.getcwd(), "checkpoints", "metrics.csv"), "w") as f:
        print("epoch, energy_train_mae, energy_valid_mae, forces_train_mae, forces_valid_mae", file=f)

    for epoch in range(1, num_epochs + 1):

        key, shuffle_key = jax.random.split(key)
        train_batches = prepare_batches(data=train_data, batch_size=batch_size, key=shuffle_key)

        train_loss = 0
        train_energy_mae = 0
        train_forces_mae = 0

        for i, batch in enumerate(train_batches):
            params, opt_state, loss, energy_mae, forces_mae = train_step(
                model_apply=model.apply,
                params=params,
                optimizer_update=optimizer.update,
                opt_state=opt_state,
                transform_state=transform_state,
                batch=batch,
                batch_size=batch_size,
                forces_weight=forces_weight
            )
            train_loss += (loss - train_loss) / (i + 1)
            train_energy_mae += (energy_mae - train_energy_mae) / (i + 1)
            train_forces_mae += (forces_mae - train_forces_mae) / (i + 1)

        valid_loss = 0
        valid_energy_mae = 0
        valid_forces_mae = 0

        for i, batch in enumerate(valid_batches):
            loss, energy_mae, forces_mae = eval_step(
                model_apply=model.apply,
                params=params,
                batch=batch,
                batch_size=batch_size,
                forces_weight=forces_weight
            )
            valid_loss += (loss - valid_loss) / (i + 1)
            valid_energy_mae += (energy_mae - valid_energy_mae) / (i + 1)
            valid_forces_mae += (forces_mae - valid_forces_mae) / (i + 1)
        
        _, transform_state = transform.update(updates=params, state=transform_state, value=valid_energy_mae)
        
        ckpt_manager.save(step=epoch, args=ocp.args.StandardSave(params))
    
        print(f"epoch: {epoch: 3d}")
        print(f"energy mae {train_energy_mae: 8.4f} {valid_energy_mae: 8.4f}")
        print(f"forces mae {train_forces_mae: 8.4f} {valid_forces_mae: 8.4f}")
        print()

        with open(os.path.join(os.getcwd(), "checkpoints", "metrics.csv"), "a") as f:
            print(f"{epoch}, {train_energy_mae}, {valid_energy_mae}, {train_forces_mae}, {valid_forces_mae}", file=f)
    
    ckpt_manager.wait_until_finished()
    
    return params



num_feats = 14
num_heads = 2
l_max = 1
num_interact = 3
num_rbf = 10
d_cut = 5.0

model = "attention"
dataset = "monomer"
num_train = 1000
num_valid = 100
num_epochs = 20
learning_rate = 0.001
forces_weight = 1.0
batch_size = 32

with open("hyperparameters.txt", "w") as f:
    print("representation = PaiNN", file=f)
    print(f"num_rbf = {num_rbf}", file=f)
    print(f"num_feats = {num_feats}", file=f)
    print(f"num_interact = {num_interact}", file=f)
    print(f"d_cut = {d_cut}", file=f)
    print(f"learning_rate = {learning_rate}", file=f)
    print(f"num_epochs = {num_epochs}", file=f)
    print(f"batch_size = {batch_size}", file=f)
    print(f"num_train = {num_train}", file=f)
    print(f"num_val = {num_valid}", file=f)
    #print(f"num_test = {num_test}", file=f)
    print(f"dataset = {dataset}", file=f)

data_key, train_key = jax.random.split(jax.random.PRNGKey(0), 2)

train_data, valid_data = prepare_data(dataset=dataset, num_train=num_train, num_valid=num_valid, key=data_key)

if model == "message_passing":
    model = MessagePassing(
        num_feats=num_feats,
        l_max=l_max,
        num_interact=num_interact,
        num_rbf=num_rbf,
        d_cut=d_cut,
    )
elif model == "attention":
    model = Attention(
        num_feats=num_feats,
        num_heads=num_heads,
        num_qkv_feats=num_feats,
        l_max=l_max,
        num_interact=num_interact,
        num_rbf=num_rbf,
        d_cut=d_cut,
    )

params = train_model(
  key=train_key,
  model=model,
  train_data=train_data,
  valid_data=valid_data,
  num_epochs=num_epochs,
  learning_rate=learning_rate,
  forces_weight=forces_weight,
  batch_size=batch_size,
)
