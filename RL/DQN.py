import torch
import torch.nn as nn
import torch.nn.functional as F
from RL.agent import Agent

class DQNagent(Agent):
    def __init__(self, nInputs, nOutputs, eps) -> None:
        super().__init__(DQN(nInputs, nOutputs), DQN(nInputs, nOutputs), eps)

class DQN(nn.Module):
    def __init__(self, observationLenght, n_actions):
        super(DQN, self).__init__()
        self.layer1 = nn.Linear(observationLenght, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, n_actions)
    def forward(self, x):
        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        return self.layer3(x)
    
    def save_weights(self, filepath):
        torch.save(self.state_dict(), filepath)

    def load_weights(self, filepath):
        self.load_state_dict(torch.load(filepath))
