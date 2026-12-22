import torch
import torch.nn as nn
from torch_geometric.nn import RGCNConv, Sequential
from RL.agent import GraphAgent

class DQRGCNagent(GraphAgent):
    def __init__(self, nInputs, nOutputs, eps) -> None:
        super().__init__(DQRGCN(nInputs, 8, 4, 9, nOutputs), DQRGCN(nInputs, 8, 4, 9, nOutputs), eps)

class DQRGCN(nn.Module):
  def __init__(self, gnnInputDim, gnnHiddenDim, gnnOutputDim, globInputDim, nActions):
    super().__init__()

    self.Gnn = Sequential('x, edge_index, edge_attr', [
        (RGCNConv(gnnInputDim, gnnHiddenDim, 3), 'x, edge_index, edge_attr -> x'),
        nn.ReLU(inplace=True),
        (RGCNConv(gnnHiddenDim, gnnOutputDim, 3), 'x, edge_index, edge_attr -> x'),
        nn.ReLU(inplace=True),
    ])

    self.GlobalLayers = nn.Sequential(
        nn.Linear(globInputDim, 8),
        nn.ReLU(inplace=True),
        nn.Linear(8, 8),
        nn.ReLU(inplace=True),
        nn.Linear(8, globInputDim),
        nn.ReLU(inplace=True)
    )

    self.OutLayers = nn.Sequential(
        nn.Linear(54*gnnOutputDim+globInputDim, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, 128),
        nn.ReLU(inplace=True),
        nn.Linear(128, nActions)
    )
  
  def forward(self, graph, glob, gnnOutputDim=4):
    # RGCNConv needs relations numbered from 0: 0 = free street, 1 = opponent's, 2 = mine
    relations = (graph.edge_attr + 1).long()
    embeds = self.Gnn(graph.x, edge_index=graph.edge_index, edge_attr=relations)
    embeds = torch.reshape(embeds, (graph.num_graphs, 54 * gnnOutputDim))
    glob = self.GlobalLayers(glob)
    output = torch.cat([embeds, glob], dim=-1)
    output = self.OutLayers(output)
    return output
  
  def save_weights(self, filepath):
    torch.save(self.state_dict(), filepath)

  def load_weights(self, filepath):
    self.load_state_dict(torch.load(filepath))
