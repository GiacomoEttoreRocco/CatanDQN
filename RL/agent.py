import copy
import random
from collections import deque, namedtuple

import torch

# action and nextOptions are positions in agent.choices. nextOptions are the ones available in nextState, none if the game was over
Transition = namedtuple("Transition", ("state", "action", "reward", "nextState", "nextOptions"))

class Agent:
    """
    A network that learns with DQN to make one kind of choice.

    The next state of a choice is the one in which the same player has to make another one of the same kind:
    that is why a choice waits in 'pending' until then, or until the end of the game.
    """
    BATCH_SIZE = 64
    GAMMA = 0.99
    TAU = 0.005
    LEARNING_RATE = 1e-3
    MEMORY_SIZE = 10000
    EPS_DECAY = 0.999

    def __init__(self, network, choices, eps):
        self.choices = list(choices)
        self.positions = {choice: position for position, choice in enumerate(self.choices)}
        self.eps = eps
        self.policyNet = network(len(self.choices))
        self.targetNet = copy.deepcopy(self.policyNet)
        self.criterion = torch.nn.SmoothL1Loss()
        self.optimizer = torch.optim.AdamW(self.policyNet.parameters(), lr=self.LEARNING_RATE)
        self.memory = deque(maxlen=self.MEMORY_SIZE)
        self.pending = {}

    def load(self, weights):
        self.policyNet.load_state_dict(weights)
        self.targetNet.load_state_dict(weights)

    def epsDecay(self):
        self.eps *= self.EPS_DECAY
        if self.eps < 0.0001:
            self.eps = 0

    ######################### CHOOSING #########################

    def step(self, state, options, playerId):
        """Chooses one of the options, after learning something from the previous choices"""
        available = [self.positions[option] for option in options]
        if playerId in self.pending:
            self.memory.append(Transition(*self.pending.pop(playerId), state, available))
        action = random.choice(available) if random.random() < self.eps else self.greedyAction(state, available)
        if self.eps > 0.005:
            self.optimize()
            self.updateTarget()
        return self.choices[action]

    def greedyAction(self, state, available):
        with torch.no_grad():
            values = self.policyNet(state)[0]
        return available[values[available].argmax().item()]

    def save(self, state, choice, reward, playerId):
        self.pending[playerId] = (state, self.positions[choice], reward)

    def endGame(self, winnerId):
        # The reward is the score, received at every move. If it stopped for the winner too, waiting with 14 points would be
        # worth more than winning: so the winner's last move is followed by itself, as if its reward went on forever.
        # winnerId is None if the game was interrupted: the last moves have no next state and are discarded
        if winnerId is not None:
            for playerId, (state, action, reward) in self.pending.items():
                self.memory.append(Transition(state, action, reward, state, [action] if playerId == winnerId else []))
        self.pending.clear()

    ######################### LEARNING #########################

    def targets(self, batch):
        reward = torch.tensor(batch.reward, dtype=torch.float)
        with torch.no_grad():
            nextValues = self.targetNet(torch.cat(batch.nextState))
        illegal = torch.ones_like(nextValues, dtype=torch.bool)
        for row, options in enumerate(batch.nextOptions):
            illegal[row, options] = False
        best = nextValues.masked_fill(illegal, float("-inf")).max(1)[0]
        return reward + self.GAMMA * best.masked_fill(illegal.all(1), 0.0)

    def optimize(self):
        if len(self.memory) < self.BATCH_SIZE:
            return
        batch = Transition(*zip(*random.sample(self.memory, self.BATCH_SIZE)))
        values = self.policyNet(torch.cat(batch.state)).gather(1, torch.tensor(batch.action).unsqueeze(1)).squeeze(1)
        loss = self.criterion(values, self.targets(batch))
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policyNet.parameters(), 100)
        self.optimizer.step()

    def updateTarget(self):
        """The target network slowly follows the other one"""
        with torch.no_grad():
            for target, policy in zip(self.targetNet.parameters(), self.policyNet.parameters()):
                target.lerp_(policy, self.TAU)
