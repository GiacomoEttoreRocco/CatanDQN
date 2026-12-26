import torch

from Catan.board import EDGES, RESOURCES
from Catan.game import POINTS_TO_WIN, TURN_MOVES, Move
from Catan.strategies import HeuristicStrategy, RandomStrategy
from RL.agent import Agent
from RL.networks import NETWORKS
from RL.state import PLACES, encode
from RL.td import TDStrategy

# What each network can choose among
CHOICES = {"macro": TURN_MOVES,
           "street": EDGES,
           "colony": range(PLACES),
           "trade": [(take, give) for take in RESOURCES for give in RESOURCES if take != give]}

# The network that chooses the parameter of a move, in the hierarchical version
SPECIALISTS = {Move.PlaceStreet: "street", Move.FreeStreet: "street", Move.InitialStreet: "street",
               Move.PlaceColony: "colony", Move.InitialColony: "colony",
               Move.TradeBank: "trade"}

# The reward is the score: these moves don't change anything but would be worth as much as the others,
# so the agent would learn to do nothing
WITHOUT_REWARD = (Move.PassTurn, Move.RollDice)

class DQNStrategy(HeuristicStrategy):
    """
    It learns with DQN how much every choice is worth. A network, the macro one, chooses the move. In the hierarchical version others
    choose where to place streets and colonies and what to trade. The remaining parameters are chosen as in the heuristic.
    """
    def __init__(self, network, hierarchical=False, eps=0):
        self.network = network
        self.hierarchical = hierarchical
        self.name = network + ("-hier" if hierarchical else "")
        self.agents = {name: Agent(NETWORKS[network], CHOICES[name], eps) for name in (CHOICES if hierarchical else ["macro"])}
        self.state = None
        self.lastMove = None # the last choices, that wait for their reward
        self.lastParameter = None

    @property
    def eps(self):
        return self.agents["macro"].eps

    def epsDecay(self):
        for agent in self.agents.values():
            agent.epsDecay()

    ######################### CHOOSING #########################

    def choose(self, player, moves):
        self.state = None
        return super().choose(player, moves)

    def ask(self, name, player, options):
        if self.state is None:
            self.state = encode(player)
        return self.agents[name].step(self.state, options, player.id)

    def chooseMove(self, player, moves):
        if len(moves) == 1:
            return moves[0]
        move = self.ask("macro", player, moves)
        if move not in WITHOUT_REWARD:
            self.lastMove = (self.state, move)
        return move

    def chooseParameter(self, player, move, options):
        name = SPECIALISTS.get(move)
        if name not in self.agents:
            return super().chooseParameter(player, move, options)
        parameter = self.ask(name, player, options)
        self.lastParameter = (name, self.state, parameter)
        return parameter

    ######################### LEARNING #########################

    def reward(self, player):
        """The score. After turn 120 it is worth less and less, to teach the agent to win soon"""
        reward = 100 if player.points >= POINTS_TO_WIN else player.points
        return reward * 0.99 ** max(0, player.game.turn - 120)

    def moveDone(self, player):
        if self.lastParameter:
            name, state, parameter = self.lastParameter
            reward = player.longestStreet() if name == "street" else self.reward(player)
            self.agents[name].save(state, parameter, reward, player.id)
            self.lastParameter = None
        # A card can impose other moves, for example two free streets: its reward is the score after them
        if self.lastMove and (not player.game.forced or player.game.winner):
            self.agents["macro"].save(*self.lastMove, self.reward(player), player.id)
            self.lastMove = None

    def endGame(self, winner):
        for agent in self.agents.values():
            agent.endGame(winner.id if winner else None)

    ######################### WEIGHTS #########################

    def save(self, path):
        weights = {name: agent.policyNet.state_dict() for name, agent in self.agents.items()}
        torch.save({"network": self.network, "hierarchical": self.hierarchical, "weights": weights}, path)

    @classmethod
    def load(cls, saved, eps=0):
        strategy = cls(saved["network"], saved["hierarchical"], eps)
        for name, weights in saved["weights"].items():
            strategy.agents[name].load(weights)
        return strategy

def createStrategy(name, eps=0):
    """'random', 'heuristic', 'TD', the kind of network of DQN ('FF', 'GNN', 'RGCN', also followed by '-hier') or a file with saved weights"""
    if name == "random":
        return RandomStrategy()
    if name == "heuristic":
        return HeuristicStrategy()
    if name == "TD":
        return TDStrategy(eps)
    if name.endswith(".pth"):
        saved = torch.load(name)
        return (DQNStrategy if "network" in saved else TDStrategy).load(saved, eps)
    network = name.removesuffix("-hier")
    if network not in NETWORKS:
        raise ValueError(f"Unknown strategy: {name}")
    return DQNStrategy(network, name.endswith("-hier"), eps)
