import random
from collections import defaultdict, deque

import torch

from Catan.strategies import RandomStrategy
from RL.networks import FeedForward
from RL.position import POSITION_FEATURES, encodePosition

class TDStrategy(RandomStrategy):
    """
    A network says how likely a player is to win from a position. Every option is tried on a copy of the game, and the one
    that leads to the best positions is chosen. The network learns with TD(λ), better if the strategy plays against itself.
    """
    name = "TD"

    LAMBDA = 0.95
    LEARNING_RATE = 1e-3
    MEMORY_SIZE = 100 # games, that count twice when both players are this strategy
    BATCHES = 20 # after every game
    BATCH_SIZE = 256
    EPS_DECAY = 0.99
    MIN_EPS = 0.02 # some random moves are always needed to learn

    def __init__(self, eps=0):
        self.eps = eps
        self.network = FeedForward(1, POSITION_FEATURES)
        self.criterion = torch.nn.BCEWithLogitsLoss()
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=self.LEARNING_RATE)
        self.positions = defaultdict(list) # the ones of this game after each move of a player, by the id of the player
        self.memory = deque(maxlen=self.MEMORY_SIZE) # the positions of the last games with their targets

    def epsDecay(self):
        if self.eps:
            self.eps = max(self.eps * self.EPS_DECAY, self.MIN_EPS)

    ######################### CHOOSING #########################

    def choose(self, player, moves):
        if random.random() < self.eps:
            return super().choose(player, moves)
        options = [(move, parameter) for move, parameters in moves.items() for parameter in parameters]
        return options[self.values(player.game, options).argmax()] if len(options) > 1 else options[0]

    def values(self, game, options):
        """How likely who has to choose is to win after each option"""
        values = torch.zeros(len(options))
        positions, probabilities, rows = [], [], []
        for row, option in enumerate(options):
            for outcome, probability in game.outcomes(*option).items():
                after = game.copy()
                player = after.player
                after.play(*option, outcome)
                if after.winner:
                    values[row] += probability
                else:
                    positions.append(encodePosition(player))
                    probabilities.append(probability)
                    rows.append(row)
        if positions:
            values.index_add_(0, torch.tensor(rows), torch.tensor(probabilities) * self.estimate(torch.tensor(positions)))
        return values

    def estimate(self, positions):
        with torch.no_grad():
            return self.network(positions).squeeze(1).sigmoid()

    ######################### LEARNING #########################

    def moveDone(self, player):
        if self.eps:
            self.positions[player.id].append(encodePosition(player))

    def endGame(self, winner):
        for playerId, positions in self.positions.items():
            positions = torch.tensor(positions)
            self.memory.append((positions, self.targets(self.estimate(positions), winner is not None and winner.id == playerId)))
        if self.positions:
            self.positions.clear()
            self.learn()

    def targets(self, values, won):
        """
        The target of each position is a mean between the value of the next one and its target, that for the last one is the result.
        So the result counts more for the last positions, and the ones before them learn from the positions they lead to.
        """
        targets = [float(won)]
        for value in values.flip(0)[:-1].tolist():
            targets.append((1 - self.LAMBDA) * value + self.LAMBDA * targets[-1])
        return torch.tensor(targets).flip(0)

    def learn(self):
        positions, targets = map(torch.cat, zip(*self.memory))
        for rows in torch.randint(len(positions), (self.BATCHES, self.BATCH_SIZE)):
            loss = self.criterion(self.network(positions[rows]).squeeze(1), targets[rows])
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()

    ######################### WEIGHTS #########################

    def save(self, path):
        torch.save({"strategy": self.name, "weights": self.network.state_dict()}, path)

    @classmethod
    def load(cls, saved, eps=0):
        strategy = cls(eps)
        strategy.network.load_state_dict(saved["weights"])
        return strategy
