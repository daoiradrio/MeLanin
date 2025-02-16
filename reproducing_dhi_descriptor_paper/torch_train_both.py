import os
import torch

import matplotlib.pyplot as plt

from melanin_dimer_dataset import MelaninDimerSet
from melanin_dimer_model import MelaninDimerModel
from torch.utils.data import DataLoader



def save_fig(fig_id, tight_layout=True, fig_extension="png", resolution=300):
    path = os.path.join(fig_id + "." + fig_extension)
    print("Saving figure", fig_id)
    if tight_layout:
        plt.tight_layout()
    plt.savefig(path, format=fig_extension, dpi=resolution)



# training parameters
num_epochs = 20
learning_rate = 1e-2
batch_size = 5
train_split = 0.6
valid_split = 0.2
test_split = 0.2

# get path to input data
data_file = os.sys.argv[1]

# initialize data sets and data loaders
full_dataset = MelaninDimerSet(data_file)
train_dataset, valid_dataset, test_dataset = torch.utils.data.random_split(full_dataset, [train_split, valid_split, test_split])
train_dataloader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_dataloader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=True)
test_dataloader = DataLoader(test_dataset, batch_size=batch_size, shuffle=True)

# initialize models
G_rel_model = MelaninDimerModel(embedding_type=data_file[:-4])
E_exc_model = MelaninDimerModel(embedding_type=data_file[:-4])

# initialize optimizers
G_rel_optimizer = torch.optim.Adam(G_rel_model.parameters(), learning_rate)
E_exc_optimizer = torch.optim.Adam(E_exc_model.parameters(), learning_rate)

# initialize loss function
loss_fn = torch.nn.MSELoss()

# loop through epochs
epochs = []
G_rel_train_losses = []
G_rel_valid_losses = []
E_exc_train_losses = []
E_exc_valid_losses = []
for epoch in range(num_epochs):
    epochs.append(epoch)
    G_rel_train_loss = 0.0
    G_rel_valid_loss = 0.0
    E_exc_train_loss = 0.0
    E_exc_valid_loss = 0.0
    # training loop
    G_rel_model.train()
    E_exc_model.train()
    for i_batch, batch in enumerate(train_dataloader):
        embedding, G_rel, E_exc = batch
        G_rel = G_rel.unsqueeze(dim=-1)
        E_exc = E_exc.unsqueeze(dim=-1)
        # G_rel model forward pass, backpropagation, update
        G_rel_optimizer.zero_grad()
        pred_G_rel = G_rel_model(embedding)
        G_rel_loss = loss_fn(pred_G_rel, G_rel)
        G_rel_loss.backward()
        G_rel_optimizer.step()
        # E_exc model forward pass, backpropagation, update
        E_exc_optimizer.zero_grad()
        pred_E_exc = E_exc_model(embedding)
        E_exc_loss = loss_fn(pred_E_exc, E_exc)
        E_exc_loss.backward()
        E_exc_optimizer.step()
        # update training losses
        G_rel_train_loss += (G_rel_loss.item() - G_rel_train_loss) / (i_batch + 1)
        E_exc_train_loss += (E_exc_loss.item() - E_exc_train_loss) / (i_batch + 1)
    # store training losses
    G_rel_train_losses.append(G_rel_train_loss)
    E_exc_train_losses.append(E_exc_train_loss)
    # validation loop
    G_rel_model.eval()
    E_exc_model.eval()
    for i_batch, batch in enumerate(valid_dataloader):
        embedding, G_rel, E_exc = batch
        G_rel = G_rel.unsqueeze(dim=-1)
        E_exc = E_exc.unsqueeze(dim=-1)
        # predict G_rel samples
        pred_G_rel = G_rel_model(embedding)
        G_rel_loss = loss_fn(pred_G_rel, G_rel)
        # predict E_exc samples
        pred_E_exc = E_exc_model(embedding)
        E_exc_loss = loss_fn(pred_E_exc, E_exc)
        # update validation losses
        G_rel_valid_loss += (G_rel_loss.item() - G_rel_valid_loss) / (i_batch + 1)
        E_exc_valid_loss += (E_exc_loss.item() - E_exc_valid_loss) / (i_batch + 1)
    # store validation losses
    G_rel_valid_losses.append(G_rel_valid_loss)
    E_exc_valid_losses.append(E_exc_valid_loss)

# create result directories if they do not exist yet
RESULTS_PATH = f"/Users/dario/side_project_melanin/dhi_dimers_nn/RESULTS_{data_file.split(sep=".")[0]}"
os.makedirs(RESULTS_PATH, exist_ok=True)
PROJECT_ROOT_DIR = "."
CHAPTER_ID = "NN_G_rel"
IMAGES_PATH = os.path.join(PROJECT_ROOT_DIR, RESULTS_PATH, "images", CHAPTER_ID)
os.makedirs(IMAGES_PATH, exist_ok=True)

# save training and validation loss curves as plot
#plt.plot(pd.DataFrame(history.history))
plt.plot(epochs, G_rel_train_losses)
#plt.grid(True)
#plt.axis([0,5000,0,70])
plt.axis([0, num_epochs, min(G_rel_train_losses), max(G_rel_train_losses)])
#save_fig(f"{IMAGES_PATH}/NN_G_rel")
plt.show()
