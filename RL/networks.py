"""The networks: each one receives a batch of states and gives a value to every possible choice"""
import torch
from torch import nn
from torch_geometric.nn import GraphConv, RGCNConv

from Catan.board import EDGES
from RL.state import PLACE_FEATURES, PLACES, PLAYER_FEATURES, STATE_PARTS

class FeedForward(nn.Sequential):
    def __init__(self, nOutputs, nInputs=sum(STATE_PARTS)):
        super().__init__(nn.Linear(nInputs, 128), nn.ReLU(),
                         nn.Linear(128, 128), nn.ReLU(),
                         nn.Linear(128, nOutputs))

class GraphNetwork(nn.Module):
    """The places are the nodes of a graph and the streets its edges, weighted with who owns them"""
    def __init__(self, nOutputs):
        super().__init__()
        # Every street is present in both directions, so that both its ends receive messages
        edges = torch.tensor(EDGES).t()
        self.register_buffer("edgeIndex", torch.cat([edges, edges.flip(0)], dim=1), persistent=False)
        self.graphLayers = nn.ModuleList([self.graphLayer(PLACE_FEATURES, 8), self.graphLayer(8, 4)])
        self.playerLayers = nn.Sequential(nn.Linear(PLAYER_FEATURES, 8), nn.ReLU(),
                                          nn.Linear(8, 8), nn.ReLU(),
                                          nn.Linear(8, PLAYER_FEATURES), nn.ReLU())
        self.outLayers = FeedForward(nOutputs, PLACES * 4 + PLAYER_FEATURES)

    def graphLayer(self, nInputs, nOutputs):
        return GraphConv(nInputs, nOutputs)

    def edgeValues(self, streets):
        return streets

    def forward(self, states):
        places, streets, player = states.split(STATE_PARTS, dim=1)
        # The states of the batch become a single graph, in which each one has its own nodes
        firstNodes = PLACES * torch.arange(len(states), device=states.device).view(1, -1, 1)
        edgeIndex = (self.edgeIndex.unsqueeze(1) + firstNodes).reshape(2, -1)
        edgeValues = self.edgeValues(torch.cat([streets, streets], dim=1).reshape(-1))
        nodes = places.reshape(-1, PLACE_FEATURES)
        for layer in self.graphLayers:
            nodes = layer(nodes, edgeIndex, edgeValues).relu()
        return self.outLayers(torch.cat([nodes.reshape(len(states), -1), self.playerLayers(player)], dim=1))

class RelationalGraphNetwork(GraphNetwork):
    """As the previous one, but free, opponents' and own streets have separate weights"""
    def graphLayer(self, nInputs, nOutputs):
        return RGCNConv(nInputs, nOutputs, num_relations=3)

    def edgeValues(self, streets):
        return (streets + 1).long() # the relations are numbered from 0

NETWORKS = {"FF": FeedForward, "GNN": GraphNetwork, "RGCN": RelationalGraphNetwork}
