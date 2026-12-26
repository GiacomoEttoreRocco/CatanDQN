"""
Makes every couple of strategies play. For example:
    python tournament.py random heuristic Weights/FF-hier-vs-random/weights0-3000.pth --games 100
"""
import argparse
import random
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import torch

from Catan.match import playGame
from RL.strategy import createStrategy

def playCouple(names, games):
    """The strategies take turns to start. Returns how many games each one won"""
    torch.set_num_threads(1)
    random.seed(0)
    strategies = [createStrategy(name) for name in names]
    wins = [0, 0]
    for i in range(games):
        order = [0, 1] if i % 2 == 0 else [1, 0]
        game, _ = playGame([strategies[position] for position in order])
        if game.winner:
            wins[order[game.winner.id - 1]] += 1
    return wins

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategies", nargs="+", help="at least two among random, heuristic and files with the weights")
    parser.add_argument("--games", type=int, default=100, help="for each couple")
    args = parser.parse_args()
    if len(args.strategies) < 2:
        parser.error("at least two strategies are needed")
    couples = list(combinations(args.strategies, 2))
    with ProcessPoolExecutor() as pool:
        for couple, wins in zip(couples, pool.map(playCouple, couples, [args.games] * len(couples))):
            withoutWinner = args.games - sum(wins)
            print(f"{couple[0]} - {couple[1]}: {wins[0]} - {wins[1]}" + (f" ({withoutWinner} without a winner)" if withoutWinner else ""), flush=True)

if __name__ == "__main__":
    main()
