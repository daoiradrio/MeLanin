import torch.nn as nn



embedding_sizes = {
    "QBB": 26,
    "QBF": 17,
    "QBS": 19,
    "MVR": 3,
    "MVS": 11
}



class MelaninDimerModel(nn.Module):

    def __init__(self, embedding_type="QBB"):
        super().__init__()

        self.layers = nn.Sequential(
            nn.Linear(embedding_sizes[embedding_type], 7),
            nn.ReLU(),
            nn.Linear(7, 7),
            nn.ReLU(),
            nn.Linear(7, 1)
        )

    
    def forward(self, x):
        return self.layers(x)
