import os
import torch

import matplotlib.pyplot as plt

from melanin_dimer_dataset import MelaninDimerSet
from melanin_dimer_model import MelaninDimerModel
from torch.utils.data import DataLoader



# training parameters
num_epochs = 200
learning_rate = 1e-2
batch_size = 32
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

# initialize model
model = MelaninDimerModel(embedding_type=data_file[:-4], property="G_rel")

# initialize optimizer
optimizer = torch.optim.SGD(model.parameters(), learning_rate)
#optimizer = torch.optim.Adam(model.parameters(), learning_rate)

# initialize loss function
loss_fn = torch.nn.MSELoss()

# loop through epochs
epochs = []
train_losses = []
valid_losses = []
for epoch in range(num_epochs):
    epochs.append(epoch+1)
    train_loss = 0.0
    valid_loss = 0.0
    # training loop
    model.train()
    for i_batch, batch in enumerate(train_dataloader):
        embedding, G_rel, _ = batch
        G_rel = G_rel.unsqueeze(dim=-1)
        # forward pass, backpropagation, update
        optimizer.zero_grad()
        pred_G_rel = model(embedding)
        loss = torch.sqrt(loss_fn(pred_G_rel, G_rel))
        loss.backward()
        optimizer.step()
        # update training loss
        train_loss += (loss.item() - train_loss) / (i_batch + 1)
    # store training loss of current epoch
    train_losses.append(train_loss)
    # validation loop
    model.eval()
    for i_batch, batch in enumerate(valid_dataloader):
        embedding, G_rel, _ = batch
        G_rel = G_rel.unsqueeze(dim=-1)
        # prediction and loss
        pred_G_rel = model(embedding)
        loss = torch.sqrt(loss_fn(pred_G_rel, G_rel))
        # update validation loss
        valid_loss += (loss.item() - valid_loss) / (i_batch + 1)
    # store validation loss of current epoch
    valid_losses.append(valid_loss)
    # print losses of current epoch
    print(f"{train_loss:.5f}   {valid_loss:.5f}")

# evaluate trained model on test set
test_loss = 0.0
model.eval()
with torch.no_grad():
    for i_batch, batch in enumerate(test_dataloader):
        embedding, G_rel, _ = batch
        G_rel = G_rel.unsqueeze(dim=-1)
        # prediction and loss
        pred_G_rel = model(embedding)
        loss = torch.sqrt(loss_fn(pred_G_rel, G_rel))
        # update test loss
        test_loss += (loss.item() - test_loss) / (i_batch + 1)
print(f"\n{test_loss:.5f}")

# plot training and validation loss curves
plt.plot(epochs, train_losses, label="Training Loss")
plt.plot(epochs, valid_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.legend()
plt.show()
