# CatanDQN

The game of Catan and some agents that learn to play it one against one, with Deep Q-Learning or with TD(λ). Giacomo Ettore Rocco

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
| `python plots.py csvFolder/FF-hier-vs-random` | Draws the results of one or more trainings. With `--turns` it draws how long the games were, that is what counts when a strategy plays against itself |
| `python tournament.py random heuristic FILE.pth` | Makes every couple of strategies play |
| `python watch.py heuristic FILE.pth` | Shows a game as if it were a video: it can be paused, moved back and forth, and played again from any move |
| `python -m unittest discover Tests` | Runs the tests |

A training writes the points of both players at turn 120 of each game (or at the end, if it comes first) and how many turns it lasted in `csvFolder/<name>`, and the weights in `Weights/<name>`. A game takes about a second.

These are the names of the strategies:
- `random` chooses everything at random.
- `heuristic` chooses the moves at random, but colonies, cities, discards and monopolies with a criterion.
- `TD` has a network that says how likely it is to win from a position. It tries every option on a copy of the game and chooses the one that leads to the best position. It learns with TD(λ), and it is meant to be trained against itself: `python train.py TD --opponent self`. It only plays one against one.
- `FF`, `GNN` and `RGCN` learn with DQN how much every move is worth. The network is feed forward, on graphs, or on graphs with different weights for each kind of street (free, own, opponent's).
- `FF-hier`, `GNN-hier` and `RGCN-hier` also have a network to place streets, one to place colonies and one to trade.
- A `.pth` file is a trained strategy.

## Code

| Folder | What it contains |
|---|---|
| `Catan` | The game, that doesn't depend on the rest: `board`, `dice`, `player`, `game` (the rules), `strategies` (without learning), `match` (plays whole games) |
| `RL` | `networks`; for DQN `state` (what the networks see), `agent` (that learns) and `strategy` (that uses the agents to play); for TD(λ) `position` (what the network sees) and `td` (that learns and plays) |
| `Graphics` | The window |
| `Tests` | The tests of the rules, of the streets, of the learning and of the window |

A game always knows who has to choose and among what:

```python
game = Game()
while game.winner is None:
    move, parameters = random.choice(list(game.choices().items()))
    game.play(move, random.choice(parameters))
```

To see what would happen with a move, it can be made on a copy of the game. If something random can come out of it, like a roll of the dice, `outcomes` says how likely each result is for what the player knows:

```python
for outcome, probability in game.outcomes(move, parameter).items():
    after = game.copy()
    after.play(move, parameter, outcome)
```

A new strategy only needs `chooseMove` and `chooseParameter`: see `Catan/strategies.py`.

### Learning

With TD(λ) the only reward is the victory. After each game, the target of a position is a mean between the estimate of the next one, that counts 1 - λ, and its target, that counts λ and for the last position is the result: 1 for a win, 0 for a loss. The same network plays for both sides, always from the point of view of who has to choose, and learns from both.

With DQN the reward of a move is the score after it, 100 for a win. After turn 120 it is worth less and less, so that winning soon is better. Passing the turn and rolling the dice have no reward, because the agent would learn to do nothing. The network that places the streets is the exception: its reward is the length of the longest street.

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
