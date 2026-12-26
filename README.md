# CatanDQN

The game of Catan and some agents that learn to play it one against one, with Deep Q-Learning. Giacomo Ettore Rocco

## Getting started

Python 3.10 or later is needed.

```
pip install -r requirements.txt
python watch.py random heuristic
```

## Programs

Each one explains all its options with `--help`.

| Program | What it does |
|---|---|
| `python train.py FF-hier` | Trains a strategy against the random one, with three seeds in parallel. `--opponent` changes who it plays against (`self` too), `--games` and `--seeds` how long it lasts |
| `python plots.py csvFolder/FF-hier-vs-random` | Draws the results of one or more trainings |
| `python tournament.py random heuristic FILE.pth` | Makes every couple of strategies play |
| `python watch.py heuristic FILE.pth` | Shows a game as if it were a video: it can be paused, moved back and forth, and played again from any move |
| `python -m unittest discover Tests` | Runs the tests |

A training writes the points of both players at turn 120 of each game (or at the end, if it comes first) in `csvFolder/<name>`, and the weights in `Weights/<name>`. With `FF-hier` a game takes about a second.

These are the names of the strategies:
- `random` chooses everything at random.
- `heuristic` chooses the moves at random, but colonies, cities, discards and monopolies with a criterion.
- `FF`, `GNN` and `RGCN` choose the moves with a network: feed forward, on graphs, or on graphs with different weights for each kind of street (free, own, opponent's).
- `FF-hier`, `GNN-hier` and `RGCN-hier` also have a network to place streets, one to place colonies and one to trade.
- A `.pth` file is a trained strategy.

## Code

| Folder | What it contains |
|---|---|
| `Catan` | The game, that doesn't depend on the rest: `board`, `dice`, `player`, `game` (the rules), `strategies` (without learning), `match` (plays whole games) |
| `RL` | `state` (what the networks see), `networks`, `agent` (DQN), `strategy` (uses the agents to play) |
| `Graphics` | The window |
| `Tests` | The tests of the rules, of the streets, of the learning and of the window |

A game always knows who has to choose and among what:

```python
game = Game()
while game.winner is None:
    move, parameters = random.choice(list(game.choices().items()))
    game.play(move, random.choice(parameters))
```

A new strategy only needs `chooseMove` and `chooseParameter`: see `Catan/strategies.py`.

The reward of a move is the score after it, 100 for a win. After turn 120 it is worth less and less, so that winning soon is better. Passing the turn and rolling the dice have no reward, because the agent would learn to do nothing. The network that places the streets is the exception: its reward is the length of the longest street.

## Rules

They are the ones of the 1v1 mode of Colonist, because they change what the agents learn. Compared to the base game:

- 15 points are needed to win, and the players don't trade with each other. [1]
- On a 7, only players with 10 or more cards discard half of them. [1] [2]
- Friendly robber: it can't be placed next to an opponent with fewer than 3 visible points, nor steal from them. Point cards are not visible. [1]
- Balanced dice: the rolls come from a deck of the 36 combinations. Recent totals are less likely, and so is a 7 for the player who rolled more of them. [1] [3]

These come from the base game [5], but are easy to forget:

- If the bank can't give a resource to everybody, nobody receives it. If only one player is owed it, they take what is left. [4]
- A development card can also be used before rolling the dice. Only one in a turn, and not in the turn it is bought.
- The robber must move to another tile.
- The development cards are 25: 14 knights, 5 points and 2 of each other kind.

Still to check on Colonist:
- [ ] How the map is made: here tiles, numbers and harbors are all random, and a 6 can be next to an 8.
- [ ] Whether the robber can go back to the desert, or on a tile next to one's own colonies (here it can).
- [ ] Whether the rule about the bank is still the same, since the source is from 2021.

[1] [1v1 guide](https://blog.colonist.io/ranked-1v1-comprehensive-strategy-guide-colonist-io/),
[2] [FAQ](https://colonist.instantdocsbase.com/doc/faq),
[3] [Designing balanced dice](https://blog.colonist.io/designing-balanced-dice/),
[4] [Settling the rules of Catan](https://blog.colonist.io/settling-the-rules-of-catan),
[5] [Base rules](https://colonist.io/catan-rules)

## Old results

`csvFolder without subgoal`, `Torneo.txt` and `Rushed thesis.pdf` come from before these rules, so they can't be compared with the new results. Also, their turn 120 came four turns earlier, because the initial placements were counted too.
