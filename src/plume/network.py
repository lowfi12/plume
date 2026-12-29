import torch
from torch import nn


def step(before, after):
    return nn.Sequential(
        nn.Conv2d(before, after, kernel_size=3, padding=1),
        nn.BatchNorm2d(after),
        nn.ReLU(),
    )


class PlumeNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.look = nn.Sequential(
            step(2, 16),
            nn.MaxPool2d(2),
            step(16, 32),
            nn.MaxPool2d(2),
            step(32, 64),
            nn.AdaptiveAvgPool2d((2, 4)),  
            nn.Flatten(),
        )
        self.describe = nn.Sequential(
            nn.Linear(64 * 2 * 4 + 6, 32),
            nn.ReLU(),
        )
        self.decide = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(32, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )

    def forward(self, pictures, facts):
        plants, images = facts.shape[:2]

        looks = self.look(pictures.flatten(0, 1))
        looks = looks.unflatten(0, (plants, images))

        notes = self.describe(torch.cat([looks, facts], dim=2))
        plant = notes.mean(dim=1)
        return self.decide(plant).squeeze(1)