"""
Trains a strategy, once for each seed. For example:
    python train.py FF-hier
    python train.py FF-hier --opponent heuristic
    python train.py Weights/FF-hier-vs-random/weights0-3000.pth --opponent self --name FF-hier-self

The points of both players at turn 120 of each game go in csvFolder/<name>, the weights in Weights/<name>.
"""
import argparse
import csv
import os
import random
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import torch

from Catan.match import playGame
from RL.strategy import RLStrategy, createStrategy

SAVE_EVERY = 1000
PRINT_EVERY = 100

def train(seed, strategyName, opponentName, name, games):
    # With such small networks more threads don't help: it is better to use them to train more seeds together
    torch.set_num_threads(1)
    random.seed(seed)
    torch.manual_seed(seed)
    strategy = createStrategy(strategyName, eps=1)
    opponent = strategy if opponentName == "self" else createStrategy(opponentName)
    learns = isinstance(strategy, RLStrategy)
    csvFolder, weightsFolder = Path("csvFolder", name), Path("Weights", name)
    csvFolder.mkdir(parents=True, exist_ok=True)
    if learns:
        weightsFolder.mkdir(parents=True, exist_ok=True)
    with open(csvFolder / f"results{seed}.csv", "w", newline="") as file:
        results = csv.writer(file)
        results.writerow([strategy.name, opponent.name])
        last = [] # the points since the last print
        for i in range(1, games + 1):
            _, points = playGame([strategy, opponent])
            results.writerow(points)
            last.append(points)
            for player in (strategy, opponent):
                player.epsDecay()
            if i % PRINT_EVERY == 0 or i == games:
                file.flush()
                means = " - ".join(f"{sum(column) / len(last):.2f}" for column in zip(*last))
                print(f"seed {seed}, {i} games: points at turn 120 {means}" + (f", eps {strategy.eps:.3f}" if learns else ""), flush=True)
                last.clear()
            if learns and (i % SAVE_EVERY == 0 or i == games):
                strategy.save(weightsFolder / f"weights{seed}-{i}.pth")

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategy", help="FF, GNN or RGCN, also followed by -hier; a file with the weights to start from; random or heuristic to have a term of comparison")
    parser.add_argument("--opponent", default="random", help="random (default), heuristic, a file with the weights or self")
    parser.add_argument("--name", help="the folder of the results (default: <strategy>-vs-<opponent>)")
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--games", type=int, default=3000, help="for each seed")
    args = parser.parse_args()
    name = args.name or f"{Path(args.strategy).stem}-vs-{Path(args.opponent).stem}"
    if Path("csvFolder", name).exists():
        parser.error(f"csvFolder/{name} already exists: choose another --name, so that its results are not lost")
    with ProcessPoolExecutor(min(args.seeds, os.cpu_count())) as pool:
        for training in [pool.submit(train, seed, args.strategy, args.opponent, name, args.games) for seed in range(args.seeds)]:
            training.result()

if __name__ == "__main__":
    main()
