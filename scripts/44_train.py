from copy import deepcopy
from importlib import import_module

import numpy as np
import pandas as pd
import torch

from plume.network import PlumeNet

train = import_module("30_train")
rate = import_module("34_power")
height = import_module("38_plume_height")
real = import_module("42_pictures")

FAKE = train.PROCESSED / "fake_pictures.npz"
IMAGES = 12
NETWORKS = 3


class Plants:
    def __init__(self, path):
        with np.load(path) as file:
            self.pictures = torch.tensor(file["pictures"])
            self.facts = torch.tensor(file["facts"])
            self.answers = torch.tensor(file["answers"])
            names = file["plants"]
        self.rows = pd.Series(names).groupby(names).indices
        self.usual = pd.Series(self.answers.numpy()).groupby(names).median()

    def draw(self, names, rng):
        """12 random images of each plant, how the network gets to see them"""
        rows = np.stack([rng.permutation(self.rows[name])[:IMAGES] for name in names])
        return self.pictures[rows], self.facts[rows], self.answers[rows]


def mirror(pictures, rng):
    chosen = rng.random(pictures.shape[:2]) < 0.5
    pictures[chosen] = pictures[chosen].flip(2)


def practise(network, data, names, level, steps, speed, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.AdamW(network.parameters(), lr=speed)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, speed, total_steps=steps)

    network.train()
    for _ in range(steps):
        pictures, facts, answers = data.draw(rng.choice(names, 32), rng)
        mirror(pictures, rng)
        answer = answers.quantile(0.5, dim=1) - level
        loss = (network(pictures, facts) - answer).abs().mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()


@torch.no_grad()
def ask(network, data, name):
    network.eval()
    pictures, facts, _ = data.draw([name] * 50, np.random.default_rng(0))
    return network(pictures, facts).mean().item()


def learn_from_fake(fake, seed):
    torch.manual_seed(seed)
    network = PlumeNet()
    practise(network, fake, fake.usual.index, fake.usual.median(), 1_000, 2e-3, seed)
    return network


def try_unseen(network, plants, seed):
    """log(real / guess) of every plant, after learning from the 14 others"""
    missing = plants.usual - [ask(network, plants, name) for name in plants.usual.index]
    guesses = {}
    for unseen in plants.usual.index:
        others = plants.usual.index.drop(unseen)
        level = missing[others].median()
        learner = deepcopy(network)
        practise(learner, plants, others, level, 40, 3e-4, seed)
        guesses[unseen] = ask(learner, plants, unseen) + level
    return pd.Series(guesses)


def main():
    fake, plants = Plants(FAKE), Plants(real.OUT)
    average, spread = fake.facts.mean(dim=0), fake.facts.std(dim=0)
    for data in (fake, plants):
        data.facts = (data.facts - average) / spread

    guesses = pd.DataFrame()
    for seed in range(NETWORKS):
        network = learn_from_fake(fake, seed)
        guesses[seed] = try_unseen(network, plants, seed)
        print(f"network {seed + 1} of {NETWORKS} is done")
    correction = np.exp(guesses.mean(axis=1))

    images = rate.add_power(pd.read_csv(height.OUT, parse_dates=["time"]))
    images["real"] = images["real_kg_h"] / images["mw"]
    images["rate"] = images["physics"] / images["seen"] / images["mw"]

    plant = images["plant"]
    usual_rate = images.groupby("plant")["rate"].transform("median")
    guess = usual_rate * plant.map(correction) * images["mw"]
    percent = 100 * guess / images["real_kg_h"]

    result = pd.DataFrame({"one_number": height.score(images, "rate")[1]})
    result["network"] = (percent - 100).abs().groupby(plant).median()
    result.loc["average"] = result.mean()
    print("\nerror of single images in %, every plant tested without having seen it:")
    print(result.round(1).to_string())


if __name__ == "__main__":
    main()
