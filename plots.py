"""
Draws the results of the trainings, one line for each folder. For example:
    python plots.py csvFolder/FF-hier-vs-random csvFolder/random-vs-random --every 50
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# In this order the ones next to each other can be told apart by colour-blind people too
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]

def readPoints(folder):
    """The points of the trained strategy: a row for each game and a column for each seed"""
    seeds = [np.loadtxt(file, delimiter=",", skiprows=1, usecols=0) for file in sorted(Path(folder).glob("results*.csv"))]
    if not seeds:
        raise FileNotFoundError(f"There are no results in {folder}")
    games = min(len(points) for points in seeds)
    return np.stack([points[:games] for points in seeds], axis=1)

def curves(points, every):
    """
    Mean, first and third quartile among the seeds, averaged over blocks of games to make them readable.
    The first array has the number of games at the end of each block.
    """
    starts = np.arange(0, len(points), every)
    ends = np.minimum(starts + every, len(points))
    statistics = points.mean(axis=1), np.percentile(points, 25, axis=1), np.percentile(points, 75, axis=1)
    return ends, *(np.add.reduceat(values, starts) / (ends - starts) for values in statistics)

def plot(folders, every):
    figure, axes = plt.subplots(figsize=(10, 5.5), layout="constrained")
    lines = []
    for folder, color in zip(folders, COLORS):
        games, mean, low, high = curves(readPoints(folder), every)
        axes.fill_between(games, low, high, color=color, alpha=0.12, linewidth=0)
        lines += axes.plot(games, mean, color=color, linewidth=2, solid_capstyle="round", label=Path(folder).name)
    axes.set_xlabel("Games played")
    axes.set_ylabel("Points at turn 120")
    axes.set_title(f"Mean of the seeds and band between the quartiles, every {every} games", loc="left", fontsize=11)
    axes.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    axes.set_axisbelow(True)
    axes.spines[["top", "right", "left"]].set_visible(False)
    axes.spines["bottom"].set_color("#b3b3b3")
    axes.tick_params(colors="#666666", length=0)
    axes.margins(x=0.01)
    if len(lines) > 1: # in the order in which the lines end, from the top
        lines.sort(key=lambda line: -line.get_ydata()[-1])
        axes.legend(handles=lines, loc="center left", bbox_to_anchor=(1, 0.5), frameon=False)
    return figure

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("folders", nargs="+", help=f"at most {len(COLORS)}")
    parser.add_argument("--every", type=int, default=50, help="how many games are averaged in each point")
    parser.add_argument("--output", help="saves the plot in this file instead of showing it")
    args = parser.parse_args()
    if len(args.folders) > len(COLORS):
        parser.error(f"at most {len(COLORS)} folders can be compared")
    figure = plot(args.folders, args.every)
    if args.output:
        figure.savefig(args.output, dpi=200)
    else:
        plt.show()

if __name__ == "__main__":
    main()
