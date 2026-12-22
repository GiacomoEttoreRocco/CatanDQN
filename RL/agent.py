import random
from collections import deque, namedtuple

import torch
from torch_geometric.data import Batch

# next_moves: the moves that were available in next_state, none if the game was over
Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'next_moves'))

class ReplayMemory():
    def __init__(self, capacity) -> None:
        self.memory = deque([], capacity)
    def push(self, *args):
        self.memory.append(Transition(*args))
    def sample(self, batch_size):
        return random.sample(self.memory, batch_size)
    def __len__(self):
        return len(self.memory)

class Agent():
    """
    Training logic shared by all the networks, so that they are compared with the same settings.

    The next state of a move is the one in which the same player has to choose again with the same network:
    that is why a move waits in 'pending' until the following step, or until the end of the game.
    """
    BATCH_SIZE = 64
    GAMMA = 0.99
    TAU = 0.005
    LEARNING_RATE = 1e-3
    MEMORY_SIZE = 10000
    EPS_DECAY = 0.999

    def __init__(self, policy_net, target_net, eps, device = torch.device("cpu")) -> None:
        self.EPS = eps
        self.device = device
        self.policy_net = policy_net.to(device)
        self.target_net = target_net.to(device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.criterion = torch.nn.SmoothL1Loss()
        self.optimizer = torch.optim.AdamW(self.policy_net.parameters(), lr=self.LEARNING_RATE)
        self.memory = ReplayMemory(self.MEMORY_SIZE)
        self.pending = {}

    def evaluate(self, net, states):
        return net(torch.cat(states).to(self.device))

    def epsDecay(self):
        self.EPS = self.EPS * self.EPS_DECAY
        if(self.EPS < 0.0001):
            self.EPS = 0

    def saveInMemory(self, state, action, reward, playerId):
        self.pending[playerId] = (state, action, reward)

    def endGame(self, winnerId):
        # The reward is the score, received at every move. If it stopped for the winner too, waiting with 14 points would be
        # worth more than winning: so the winner's last move is followed by itself, as if its reward went on forever.
        # winnerId is None if the game was interrupted: the last moves have no next state and are discarded
        if(winnerId is not None):
            for playerId, (state, action, reward) in self.pending.items():
                self.memory.push(state, action, reward, state, [action] if playerId == winnerId else [])
        self.pending.clear()

    def step(self, state, availableMoves, playerId):
        if(playerId in self.pending):
            self.memory.push(*self.pending.pop(playerId), state, availableMoves)
        action = self.selectMove(state, availableMoves)
        if(self.EPS > 0.005):
            self.optimize_model()
            self.softUpdate()
        return action

    def selectMove(self, state, availableMoves):
        if(random.random() < self.EPS):
            return random.choice(availableMoves)
        return self.greedyAction(state, availableMoves)

    def greedyAction(self, state, availableMoves):
        with torch.no_grad():
            q_values = self.evaluate(self.policy_net, [state])[0]
        return availableMoves[q_values[availableMoves].argmax().item()]

    def targets(self, batch):
        reward = torch.tensor(batch.reward, dtype=torch.float, device=self.device)
        with torch.no_grad():
            next_q_values = self.evaluate(self.target_net, batch.next_state)
            illegal = torch.ones_like(next_q_values, dtype=torch.bool)
            for row, moves in enumerate(batch.next_moves):
                illegal[row, moves] = False
            next_values = next_q_values.masked_fill(illegal, float('-inf')).max(1)[0]
        return reward + self.GAMMA * next_values.masked_fill(illegal.all(1), 0.0)

    def optimize_model(self):
        if len(self.memory) < self.BATCH_SIZE:
            return
        batch = Transition(*zip(*self.memory.sample(self.BATCH_SIZE)))
        action = torch.tensor(batch.action, device=self.device).unsqueeze(1)
        q_values = self.evaluate(self.policy_net, batch.state).gather(1, action).squeeze(1)
        loss = self.criterion(q_values, self.targets(batch))
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_value_(self.policy_net.parameters(), 100)
        self.optimizer.step()

    def softUpdate(self):
        target_net_state_dict = self.target_net.state_dict()
        policy_net_state_dict = self.policy_net.state_dict()
        for key in policy_net_state_dict:
            target_net_state_dict[key] = policy_net_state_dict[key]*self.TAU + target_net_state_dict[key]*(1-self.TAU)
        self.target_net.load_state_dict(target_net_state_dict)

class GraphAgent(Agent):
    # Here a state is the couple (graph of the board, global features of the player)
    def evaluate(self, net, states):
        graphs, globs = zip(*states)
        return net(Batch.from_data_list(graphs).to(self.device), torch.cat(globs).to(self.device))
