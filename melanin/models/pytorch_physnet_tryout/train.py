#!/usr/bin/env python3
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import os
import sys
import argparse
import logging
import string
import random
from shutil import copyfile
from datetime import datetime
from melanin.models.physnet.NeuralNetwork import NeuralNetwork
from melanin.models.physnet.activation_fn import shifted_softplus
from melanin.data.dataset import MelaninDatamodule

#used for creating a "unique" id for a run (almost impossible to generate the same twice)
def id_generator(size=8, chars=string.ascii_uppercase + string.ascii_lowercase + string.digits):
    return ''.join(random.SystemRandom().choice(chars) for _ in range(size))

logging.basicConfig(filename='train.log',level=logging.DEBUG)

#define command line arguments
parser = argparse.ArgumentParser(fromfile_prefix_chars='@')
parser.add_argument("--restart", type=str, default=None,  help="restart training from a specific folder")
parser.add_argument("--num_features", type=int,   help="dimensionality of feature vectors")
parser.add_argument("--num_basis", type=int,   help="number of radial basis functions")
parser.add_argument("--num_blocks", type=int,   help="number of interaction blocks")
parser.add_argument("--num_residual_atomic", type=int,   help="number of residual layers for atomic refinements")
parser.add_argument("--num_residual_interaction", type=int,   help="number of residual layers for the message phase")
parser.add_argument("--num_residual_output", type=int,   help="number of residual layers for the output blocks")
parser.add_argument("--cutoff", default=10.0, type=float, help="cutoff distance for short range interactions")
parser.add_argument("--use_electrostatic", default=1, type=int,   help="use electrostatics in energy prediction (0/1)")
parser.add_argument("--use_dispersion", default=1, type=int,   help="use dispersion in energy prediction (0/1)")
parser.add_argument("--grimme_s6", default=None, type=float, help="grimme s6 dispersion coefficient")
parser.add_argument("--grimme_s8", default=None, type=float, help="grimme s8 dispersion coefficient")
parser.add_argument("--grimme_a1", default=None, type=float, help="grimme a1 dispersion coefficient")
parser.add_argument("--grimme_a2", default=None, type=float, help="grimme a2 dispersion coefficient")
parser.add_argument("--dataset", type=str,   help="file path to dataset")
parser.add_argument("--num_train", type=int,   help="number of training samples")
parser.add_argument("--num_valid", type=int,   help="number of validation samples")
parser.add_argument("--num_test", type=int, default=0, help="number of test samples")
parser.add_argument("--seed", default=42, type=int,   help="seed for splitting dataset into training/validation/test")
parser.add_argument("--max_steps", type=int,   help="maximum number of training steps")
parser.add_argument("--learning_rate", default=0.001, type=float, help="learning rate used by the optimizer")
parser.add_argument("--max_norm", default=1000.0, type=float, help="max norm for gradient clipping")
parser.add_argument("--ema_decay", default=0.999, type=float, help="exponential moving average decay (not yet implemented)")
parser.add_argument("--l2lambda", type=float, help="lambda multiplier for l2 loss (regularization)")
parser.add_argument("--nhlambda", type=float, help="lambda multiplier for non-hierarchicality loss (regularization)")
parser.add_argument("--decay_steps", type=int, help="decay the learning rate every N steps by decay_rate")
parser.add_argument("--decay_rate", type=float, help="factor with which the learning rate gets multiplied by every decay_steps steps")
parser.add_argument("--batch_size", type=int, help="batch size used per training step")
parser.add_argument("--valid_batch_size", type=int, help="batch size used for going through validation_set")
parser.add_argument('--force_weight',  default=52.91772105638412, type=float, help="force contribution to the loss function relative to the energy contribution")
parser.add_argument('--charge_weight', default=14.399645351950548, type=float, help="charge contribution to the loss function relative to the energy contribution")
parser.add_argument('--summary_interval', type=int, help="write a summary every N steps")
parser.add_argument('--validation_interval', type=int, help="check performance on validation set every N steps")
parser.add_argument('--save_interval', type=int, help="save progress every N steps")
parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu', help="device to use (cuda/cpu)")

#if no command line arguments are present, config file is parsed
config_file='config.txt'
if len(sys.argv) == 1:
    if os.path.isfile(config_file):
        args = parser.parse_args(["@"+config_file])
    else:
        args = parser.parse_args(["--help"])
else:
    args = parser.parse_args()

# Set device
device = torch.device(args.device)
logging.info(f"Using device: {device}")

#create directories
#a unique directory name is created for this run based on the input
if args.restart is None:
    directory=datetime.utcnow().strftime("%Y%m%d%H%M%S") + "_" + id_generator() +"_F"+str(args.num_features)+"K"+str(args.num_basis)+"b"+str(args.num_blocks)+"a"+str(args.num_residual_atomic)+"i"+str(args.num_residual_interaction)+"o"+str(args.num_residual_output)+"cut"+str(args.cutoff)+"e"+str(args.use_electrostatic)+"d"+str(args.use_dispersion)+"l2"+str(args.l2lambda)+"nh"+str(args.nhlambda)
else:
    directory=args.restart

logging.info("creating directories...")
if not os.path.exists(directory):
    os.makedirs(directory)
best_dir = os.path.join(directory, 'best')
if not os.path.exists(best_dir):
    os.makedirs(best_dir)
log_dir = os.path.join(directory, 'logs')
if not os.path.exists(log_dir):
    os.makedirs(log_dir)
best_loss_file  = os.path.join(best_dir, 'best_loss.npz')
best_checkpoint = os.path.join(best_dir, 'best_model.pt')
step_checkpoint = os.path.join(log_dir,  'model.pt')

#write config file (to restore command line arguments)
logging.info("writing args to file...")
with open(os.path.join(directory, config_file), 'w') as f:
    for arg in vars(args):
        f.write('--'+ arg + '='+ str(getattr(args, arg)) + "\\n")

#load dataset
logging.info("loading dataset...")
# args.dataset should be the dataset name (e.g., 'DHI', 'DHICA')
# The processed data will be stored in a 'processed_data' directory
data_path = os.path.join(os.path.dirname(args.dataset), 'processed_data', os.path.basename(args.dataset))
datamodule = MelaninDatamodule(
    num_train=args.num_train,
    num_val=args.num_valid,
    num_test=args.num_test,
    dataset=os.path.basename(args.dataset),
    data_path=data_path
)

# Calculate dataset statistics for normalization from training set
logging.info("calculating dataset statistics...")
train_dataset = datamodule.train_dataset

# Calculate energy per atom statistics for training set
EperA_list = []
for i in range(len(train_dataset)):
    N_sample, Z_sample, R_sample, E_sample, F_sample, Q_sample, Qa_sample = train_dataset[i]
    # E_sample is a tensor of shape (1,), N_sample is a tensor of shape (1,)
    EperA_list.append((E_sample.item() / N_sample.item()))

EperA_mean = np.mean(EperA_list)
EperA_stdev = np.std(EperA_list)

logging.info(f"Energy per atom - mean: {EperA_mean:.6f}, stdev: {EperA_stdev:.6f}")

# Collate function to generate neighbor lists
def collate_fn(batch):
    """Custom collate function to handle variable-sized molecules and generate neighbor lists"""
    # Unpack batch: each item is (N, Z, R, E, F, Q, Qa)
    N_list, Z_list, R_list, E_list, F_list, Q_list, Qa_list = zip(*batch)
    
    # Initialize result dictionary
    result = {
        'E': [], 'F': [], 'Z': [], 'Q': [], 'Qa': [], 'R': [],
        'idx_i': [], 'idx_j': [], 'batch_seg': []
    }
    
    N_atoms_total = 0
    
    for mol_idx, (N, Z, R, E, F, Q, Qa) in enumerate(batch):
        # N is shape (1,), extract the scalar
        num_atoms = N.item()
        
        # Append molecular properties
        result['E'].append(E)  # Shape: (1,)
        result['Q'].append(Q)  # Shape: (1,)
        
        # Append atomic properties (only first num_atoms)
        result['Z'].append(Z[:num_atoms])      # Shape: (num_atoms,)
        result['R'].append(R[:num_atoms])      # Shape: (num_atoms, 3)
        result['F'].append(F[:num_atoms])      # Shape: (num_atoms, 3)
        result['Qa'].append(Qa[:num_atoms])    # Shape: (num_atoms,)
        
        # Generate dense neighbor list: all pairs (i,j) where i != j
        # This matches DataContainer behavior: N*(N-1) pairs per molecule
        for i in range(num_atoms):
            for j in range(num_atoms):
                if i != j:
                    result['idx_i'].append(i + N_atoms_total)
                    result['idx_j'].append(j + N_atoms_total)
        
        # Batch segment: which molecule each atom belongs to
        result['batch_seg'].extend([mol_idx] * num_atoms)
        
        N_atoms_total += num_atoms
    
    # Concatenate all tensors
    final_result = {
        'E': torch.cat(result['E'], dim=0),           # Shape: (batch_size,)
        'Q': torch.cat(result['Q'], dim=0),           # Shape: (batch_size,)
        'Z': torch.cat(result['Z'], dim=0),           # Shape: (total_atoms,)
        'R': torch.cat(result['R'], dim=0),           # Shape: (total_atoms, 3)
        'F': torch.cat(result['F'], dim=0),           # Shape: (total_atoms, 3)
        'Qa': torch.cat(result['Qa'], dim=0),         # Shape: (total_atoms,)
        'idx_i': torch.tensor(result['idx_i'], dtype=torch.long),  # Shape: (total_pairs,)
        'idx_j': torch.tensor(result['idx_j'], dtype=torch.long),  # Shape: (total_pairs,)
        'batch_seg': torch.tensor(result['batch_seg'], dtype=torch.long),  # Shape: (total_atoms,)
    }
    
    return final_result

# Create dataloaders using MelaninDataset from datamodule
train_dataset = datamodule.train_dataset
valid_dataset = datamodule.val_dataset
test_dataset = datamodule.test_dataset

train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
valid_loader = DataLoader(valid_dataset, batch_size=args.valid_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=args.valid_batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

#create neural network
logging.info("creating neural network...")
model = NeuralNetwork(
    F=args.num_features,           
    K=args.num_basis,                
    sr_cut=args.cutoff,              
    num_blocks=args.num_blocks, 
    num_residual_atomic=args.num_residual_atomic,
    num_residual_interaction=args.num_residual_interaction,
    num_residual_output=args.num_residual_output,
    use_electrostatic=(args.use_electrostatic==1),
    use_dispersion=(args.use_dispersion==1),
    s6=args.grimme_s6,
    s8=args.grimme_s8,
    a1=args.grimme_a1,
    a2=args.grimme_a2,
    Eshift=EperA_mean,  
    Escale=EperA_stdev,   
    activation_fn=shifted_softplus, 
    seed=None
).to(device)

logging.info(f"Model has {sum(p.numel() for p in model.parameters())} parameters")

# Create optimizer
optimizer = optim.Adam(model.parameters(), lr=args.learning_rate)

# Learning rate scheduler
if args.decay_steps and args.decay_rate:
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.decay_steps, gamma=args.decay_rate)
else:
    scheduler = None

# TensorBoard writer
summary_writer = SummaryWriter(log_dir=log_dir)

# Load checkpoint if restarting
start_step = 0
if args.restart and os.path.exists(step_checkpoint):
    logging.info(f"Loading checkpoint from {step_checkpoint}...")
    checkpoint = torch.load(step_checkpoint, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    start_step = checkpoint['step']
    if scheduler and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
    logging.info(f"Resumed from step {start_step}")

# Load best loss
if os.path.isfile(best_loss_file):
    loss_file   = np.load(best_loss_file)
    best_loss   = loss_file["loss"].item()
    best_emae   = loss_file["emae"].item()
    best_ermse  = loss_file["ermse"].item()
    best_fmae   = loss_file["fmae"].item()
    best_frmse  = loss_file["frmse"].item()
    best_qmae   = loss_file["qmae"].item()
    best_qrmse  = loss_file["qrmse"].item()
    best_step   = loss_file["step"].item()
else:
    best_loss  = np.inf
    best_emae  = np.inf
    best_ermse = np.inf
    best_fmae  = np.inf
    best_frmse = np.inf
    best_qmae  = np.inf
    best_qrmse = np.inf
    best_step  = 0
    np.savez(best_loss_file, loss=best_loss, emae=best_emae,   ermse=best_ermse, 
                                             fmae=best_fmae,   frmse=best_frmse, 
                                             qmae=best_qmae,   qrmse=best_qrmse, 
                                             step=best_step)

def calculate_errors(val1, val2):
    """Calculate MSE and MAE"""
    delta = torch.abs(val1 - val2)
    delta2 = delta**2
    mse = torch.mean(delta2)
    mae = torch.mean(delta)
    loss = mae  # mean absolute error loss
    return loss, mse, mae

def compute_loss(model, batch, compute_forces=True):
    """Compute loss for a batch"""
    Z = batch['Z'].to(device)
    R = batch['R'].to(device)
    R.requires_grad_(True)
    idx_i = batch['idx_i'].to(device)
    idx_j = batch['idx_j'].to(device)
    batch_seg = batch['batch_seg'].to(device) if batch['batch_seg'] is not None else torch.zeros_like(Z, dtype=torch.long)
    Q_ref = batch['Q'].to(device) if batch['Q'] is not None else None
    
    # Forward pass
    Ea, Qa, Dij, nhloss = model.atomic_properties(Z, R, idx_i, idx_j)
    
    # Calculate energy and forces
    if compute_forces and 'F' in batch and batch['F'] is not None:
        energy, forces = model.energy_and_forces_from_atomic_properties(Ea, Qa, Dij, Z, R, idx_i, idx_j, Q_ref, batch_seg)
    else:
        energy = model.energy_from_atomic_properties(Ea, Qa, Dij, Z, R, idx_i, idx_j, Q_ref, batch_seg)
        forces = None
    
    # Calculate total charge
    if batch_seg is not None:
        num_mols = batch_seg.max().item() + 1
        Q_tot = torch.zeros(num_mols, device=device)
        Q_tot.index_add_(0, batch_seg, Qa)
    else:
        Q_tot = Qa.sum()
    
    # Calculate losses
    losses = {}
    
    # Energy loss (always present in MelaninDataset)
    if 'E' in batch and batch['E'] is not None:
        E_ref = batch['E'].to(device)
        eloss, emse, emae = calculate_errors(E_ref, energy)
        losses['eloss'], losses['emse'], losses['emae'] = eloss, emse, emae
    

    # Force loss (always present in MelaninDataset)
    if 'F' in batch and batch['F'] is not None and forces is not None:
        F_ref = batch['F'].to(device)
        floss, fmse, fmae = calculate_errors(F_ref, forces)
        losses['floss'], losses['fmse'], losses['fmae'] = floss, fmse, fmae
    
    # Charge loss (always present in MelaninDataset)
    if 'Q' in batch and batch['Q'] is not None:
        qloss, qmse, qmae = calculate_errors(Q_ref, Q_tot)
        losses['qloss'], losses['qmse'], losses['qmae'] = qloss, qmse, qmae
    
    # Atomic charge loss (always present in MelaninDataset)
    if 'Qa' in batch and batch['Qa'] is not None:
        Qa_ref = batch['Qa'].to(device)
        qaloss, qamse, qamae = calculate_errors(Qa_ref, Qa)
        losses['qaloss'], losses['qamse'], losses['qamae'] = qaloss, qamse, qamae
        # Override charge loss with atomic charge loss if available
        losses['qloss'] = qaloss
    

    # Calculate L2 regularization
    l2loss = sum(torch.sum(p ** 2) for p in model.parameters() if p.requires_grad)
    
    # Total loss
    total_loss = losses.get('eloss', 0.0)
    if 'floss' in losses:
        total_loss = total_loss + args.force_weight * losses['floss']
    if 'qloss' in losses:
        total_loss = total_loss + args.charge_weight * losses['qloss']
    total_loss = total_loss + args.nhlambda * nhloss + args.l2lambda * l2loss
    
    losses['total_loss'] = total_loss
    losses['nhloss'] = nhloss
    losses['l2loss'] = l2loss
    
    return losses

# Training loop
logging.info("starting training...")
step = start_step
train_loader_iter = iter(train_loader)

# Training metrics
train_metrics = {'loss': [], 'emse': [], 'emae': [], 'fmse': [], 'fmae': [], 'qmse': [], 'qmae': []}

while step < args.max_steps:
    step += 1
    model.train()
    
    # Get batch
    try:
        batch = next(train_loader_iter)
    except StopIteration:
        train_loader_iter = iter(train_loader)
        batch = next(train_loader_iter)
    
    # Forward pass
    losses = compute_loss(model, batch, compute_forces=True)
    
    # Backward pass
    optimizer.zero_grad()
    losses['total_loss'].backward()
    
    # Gradient clipping
    if args.max_norm > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_norm)
    
    optimizer.step()
    
    # Update learning rate
    if scheduler:
        scheduler.step()
    
    # Track metrics
    train_metrics['loss'].append(losses['total_loss'].item())
    for key in ['emse', 'emae', 'fmse', 'fmae', 'qmse', 'qmae']:
        if key in losses:
            train_metrics[key].append(losses[key].item())
    
    # Save checkpoint
    if step % args.save_interval == 0:
        checkpoint = {
            'step': step,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
        }
        if scheduler:
            checkpoint['scheduler_state_dict'] = scheduler.state_dict()
        torch.save(checkpoint, step_checkpoint)
        logging.info(f"Saved checkpoint at step {step}")
    
    # Validation
    if step % args.validation_interval == 0:
        model.eval()
        valid_metrics = {'loss': [], 'emse': [], 'emae': [], 'fmse': [], 'fmae': [], 'qmse': [], 'qmae': []}
        
        with torch.no_grad():
            for batch in valid_loader:
                losses = compute_loss(model, batch, compute_forces=False)
                valid_metrics['loss'].append(losses['total_loss'].item())
                for key in ['emse', 'emae', 'fmse', 'fmae', 'qmse', 'qmae']:
                    if key in losses:
                        valid_metrics[key].append(losses[key].item())
        
        # Average metrics
        valid_loss = np.mean(valid_metrics['loss'])
        results = {"loss_valid": valid_loss}
        if valid_metrics['emae']:
            results["energy_mae_valid"] = np.mean(valid_metrics['emae'])
            results["energy_rmse_valid"] = np.sqrt(np.mean(valid_metrics['emse']))
        if valid_metrics['fmae']:
            results["forces_mae_valid"] = np.mean(valid_metrics['fmae'])
            results["forces_rmse_valid"] = np.sqrt(np.mean(valid_metrics['fmse']))
        if valid_metrics['qmae']:
            results["charge_mae_valid"] = np.mean(valid_metrics['qmae'])
            results["charge_rmse_valid"] = np.sqrt(np.mean(valid_metrics['qmse']))
        
        # Save best model
        if valid_loss < best_loss:
            best_loss = valid_loss
            if 'energy_mae_valid' in results:
                best_emae = results["energy_mae_valid"]
                best_ermse = results["energy_rmse_valid"]
            if 'forces_mae_valid' in results:
                best_fmae = results["forces_mae_valid"]
                best_frmse = results["forces_rmse_valid"]
            if 'charge_mae_valid' in results:
                best_qmae = results["charge_mae_valid"]
                best_qrmse = results["charge_rmse_valid"]
            best_step = step
            
            np.savez(best_loss_file, loss=best_loss, emae=best_emae, ermse=best_ermse, 
                     fmae=best_fmae, frmse=best_frmse, qmae=best_qmae, qrmse=best_qrmse, 
                     step=best_step)
            torch.save(model.state_dict(), best_checkpoint)
            logging.info(f"New best model at step {step}: loss={best_loss:.6f}")
        
        # Log validation metrics
        for key, value in results.items():
            summary_writer.add_scalar(key, value, step)
        
        print(f"Step {step}/{args.max_steps} - Valid Loss: {valid_loss:.6f} - Best: {best_loss:.6f}")
    
    # Write training summaries
    if step % args.summary_interval == 0 and step > 0:
        results = {"loss_train": np.mean(train_metrics['loss'])}
        if train_metrics['emae']:
            results["energy_mae_train"] = np.mean(train_metrics['emae'])
            results["energy_rmse_train"] = np.sqrt(np.mean(train_metrics['emse']))
        if train_metrics['fmae']:
            results["forces_mae_train"] = np.mean(train_metrics['fmae'])
            results["forces_rmse_train"] = np.sqrt(np.mean(train_metrics['fmse']))
        if train_metrics['qmae']:
            results["charge_mae_train"] = np.mean(train_metrics['qmae'])
            results["charge_rmse_train"] = np.sqrt(np.mean(train_metrics['qmse']))
        
        for key, value in results.items():
            summary_writer.add_scalar(key, value, step)
        
        # Reset training metrics
        train_metrics = {'loss': [], 'emse': [], 'emae': [], 'fmse': [], 'fmae': [], 'qmse': [], 'qmae': []}
        
        if 'energy_mae_train' in results:
            print(f"Step {step}/{args.max_steps} - Train Loss: {results['loss_train']:.6f} - EMAE: {results['energy_mae_train']:.6f}")

summary_writer.close()
logging.info("Training complete!")

# Test evaluation on best model
if args.num_test > 0 and len(test_dataset) > 0:
    logging.info("Evaluating best model on test set...")
    
    # Load best model
    if os.path.exists(best_checkpoint):
        logging.info(f"Loading best model from {best_checkpoint}...")
        model.load_state_dict(torch.load(best_checkpoint, map_location=device))
        model.eval()
        
        # Evaluate on test set
        test_metrics = {'loss': [], 'emse': [], 'emae': [], 'fmse': [], 'fmae': [], 'qmse': [], 'qmae': []}
        
        with torch.no_grad():
            for batch in test_loader:
                losses = compute_loss(model, batch, compute_forces=False)
                test_metrics['loss'].append(losses['total_loss'].item())
                for key in ['emse', 'emae', 'fmse', 'fmae', 'qmse', 'qmae']:
                    if key in losses:
                        test_metrics[key].append(losses[key].item())
        
        # Calculate and log test results
        test_loss = np.mean(test_metrics['loss'])
        test_results = {"loss_test": test_loss}
        
        if test_metrics['emae']:
            test_results["energy_mae_test"] = np.mean(test_metrics['emae'])
            test_results["energy_rmse_test"] = np.sqrt(np.mean(test_metrics['emse']))
        if test_metrics['fmae']:
            test_results["forces_mae_test"] = np.mean(test_metrics['fmae'])
            test_results["forces_rmse_test"] = np.sqrt(np.mean(test_metrics['fmse']))
        if test_metrics['qmae']:
            test_results["charge_mae_test"] = np.mean(test_metrics['qmae'])
            test_results["charge_rmse_test"] = np.sqrt(np.mean(test_metrics['qmse']))
        
        # Save test results
        test_results_file = os.path.join(best_dir, 'test_results.npz')
        np.savez(test_results_file, **test_results)
        
        # Log test results
        logging.info("=" * 60)
        logging.info("TEST SET RESULTS (Best Model)")
        logging.info("=" * 60)
        logging.info(f"Test Loss: {test_loss:.6f}")
        if 'energy_mae_test' in test_results:
            logging.info(f"Energy  MAE:  {test_results['energy_mae_test']:.6f} eV")
            logging.info(f"Energy  RMSE: {test_results['energy_rmse_test']:.6f} eV")
        if 'forces_mae_test' in test_results:
            logging.info(f"Forces  MAE:  {test_results['forces_mae_test']:.6f} eV/Angstrom")
            logging.info(f"Forces  RMSE: {test_results['forces_rmse_test']:.6f} eV/Angstrom")
        if 'charge_mae_test' in test_results:
            logging.info(f"Charges MAE:  {test_results['charge_mae_test']:.6f} e")
            logging.info(f"Charges RMSE: {test_results['charge_rmse_test']:.6f} e")
        logging.info("=" * 60)
        
        # Print to console as well
        print("\n" + "=" * 60)
        print("TEST SET RESULTS (Best Model)")
        print("=" * 60)
        print(f"Test Loss: {test_loss:.6f}")
        if 'energy_mae_test' in test_results:
            print(f"Energy  MAE:  {test_results['energy_mae_test']:.6f} eV")
            print(f"Energy  RMSE: {test_results['energy_rmse_test']:.6f} eV")
        if 'forces_mae_test' in test_results:
            print(f"Forces  MAE:  {test_results['forces_mae_test']:.6f} eV/Angstrom")
            print(f"Forces  RMSE: {test_results['forces_rmse_test']:.6f} eV/Angstrom")
        if 'charge_mae_test' in test_results:
            print(f"Charges MAE:  {test_results['charge_mae_test']:.6f} e")
            print(f"Charges RMSE: {test_results['charge_rmse_test']:.6f} e")
        print("=" * 60 + "\n")
    else:
        logging.warning(f"Best model checkpoint not found at {best_checkpoint}. Skipping test evaluation.")
else:
    logging.info("No test set specified. Skipping test evaluation.")
