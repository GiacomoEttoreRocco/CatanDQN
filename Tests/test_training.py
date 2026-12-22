import contextlib
import io
import os
import random
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import Classes as c
import mainSaveWeights
from Classes.Strategy.RanPlayer import RandomPlayer
from Classes.Strategy.RLStrategyFF import ReinforcementLearningStrategyFf
from Classes.Strategy.RLStrategyFFhier import ReinforcementLearningStrategyFfHier
from Classes.Strategy.RLStrategyGNN import ReinforcementLearningStrategyGnn
from Classes.Strategy.RLStrategyGNNhier import ReinforcementLearningStrategyGnnHier
from Classes.Strategy.RLStrategyRGCN import ReinforcementLearningStrategyRgcn
from Classes.Strategy.RLStrategyRGCNhier import ReinforcementLearningStrategyRgcnHier
from RL.agent import Transition
from RL.DQN import DQNagent
from helpers import bank, board, newGame, placeStreets

STRATEGIES = [ReinforcementLearningStrategyFf, ReinforcementLearningStrategyFfHier, ReinforcementLearningStrategyGnn,
              ReinforcementLearningStrategyGnnHier, ReinforcementLearningStrategyRgcn, ReinforcementLearningStrategyRgcnHier]

def networks(strategy):
    return {name: getattr(strategy, name) for name in ("macroDQN", "streetDQN", "colonyDQN", "tradeDQN") if hasattr(strategy, name)}

def quiet():
    return contextlib.redirect_stdout(io.StringIO())

def newController(*strategies):
    board().reset()
    bank().reset()
    return c.GameController.GameController(list(strategies), 0)

class TestTargets(unittest.TestCase):
    def setUp(self):
        self.agent = DQNagent(2, 3, 0)
        self.state = torch.zeros(1, 2)
        for net in (self.agent.policy_net, self.agent.target_net):
            net.forward = lambda x: torch.tensor([[1.0, 50.0, 7.0]]).repeat(len(x), 1)

    def target(self, *transition):
        return self.agent.targets(Transition(*zip(transition))).item()

    def testOnlyAvailableMovesAreConsidered(self):
        self.assertAlmostEqual(self.target(self.state, 0, 2, self.state, [0, 2]), 2 + 0.99 * 7, places=4)

    def testNothingAfterTheEndOfTheGame(self):
        self.assertAlmostEqual(self.target(self.state, 0, 100, self.state, []), 100, places=4)

class TestPendingMoves(unittest.TestCase):
    def setUp(self):
        self.agent = DQNagent(2, 3, 0)
        self.states = [torch.full((1, 2), float(i)) for i in range(3)]

    def testNextStateIsTheNextChoiceOfTheSamePlayer(self):
        self.agent.step(self.states[0], [0, 1], 1)
        self.agent.saveInMemory(self.states[0], 0, 5, 1)
        self.agent.step(self.states[1], [1], 2) # another player with the same network
        self.assertEqual(len(self.agent.memory), 0)
        self.agent.step(self.states[2], [0, 2], 1)
        self.assertEqual(self.agent.memory.memory[0], (self.states[0], 0, 5, self.states[2], [0, 2]))

    def testEndOfTheGame(self):
        for winnerId, expected in ((1, [[0]]), (2, [[]]), (None, [])): # won, lost, interrupted
            self.agent.memory.memory.clear()
            self.agent.saveInMemory(self.states[0], 0, 14, 1)
            self.agent.endGame(winnerId)
            self.assertEqual([t.next_moves for t in self.agent.memory.memory], expected)
            self.assertEqual(self.agent.pending, {})

class TestLearning(unittest.TestCase):
    def testLearnsAKnownGame(self):
        # A corridor of 4 cells: move 0 goes back, 1 goes forward, 2 is never available. Only getting out is worth points
        random.seed(0)
        torch.manual_seed(0)
        agent = DQNagent(4, 3, 1)
        agent.GAMMA = 0.5
        agent.TAU = 0.05
        cells = torch.eye(4)
        for _ in range(120):
            cell = 0
            while cell < 4:
                state = cells[[cell]]
                move = agent.step(state, [0, 1], 1)
                cell = cell + 1 if move == 1 else max(cell - 1, 0)
                agent.saveInMemory(state, move, 10 if cell == 4 else 0, 1)
            agent.endGame(2) # nothing more after getting out
        with torch.no_grad():
            values = agent.policy_net(cells)
        for cell, expected in enumerate([1.25, 2.5, 5, 10]):
            self.assertAlmostEqual(values[cell, 1].item(), expected, delta=0.5)
            self.assertGreater(values[cell, 1].item(), values[cell, 0].item())

    def testWinningIsBetterThanWaiting(self):
        # With 14 points: move 0 waits and receives the score, move 1 wins
        random.seed(0)
        torch.manual_seed(0)
        agent = DQNagent(2, 2, 1)
        state = torch.ones(1, 2)
        for _ in range(300):
            move = agent.step(state, [0, 1], 1)
            agent.saveInMemory(state, move, 100 if move == 1 else 14, 1)
            if(move == 1):
                agent.endGame(1)
        self.assertEqual(agent.greedyAction(state, [0, 1]), 1)

class TestGraph(unittest.TestCase):
    def testStreetsInBothDirections(self):
        player = newGame().players[0]
        placeStreets(player, (2, 10))
        graph = board().boardStateGraph(player)
        edges = {tuple(e): owner for e, owner in zip(graph.edge_index.t().tolist(), graph.edge_attr.tolist())}
        self.assertEqual(len(edges), 144)
        self.assertEqual({e for e, owner in edges.items() if owner == 1}, {(2, 10), (10, 2)})

    def testRgcnUsesFreeStreets(self):
        player = newGame().players[0]
        agent = ReinforcementLearningStrategyRgcn(0).macroDQN
        with mock.patch.object(agent.policy_net.Gnn, "forward", side_effect=lambda x, edge_index, edge_attr: seen.append(edge_attr) or torch.zeros(54, 4)):
            seen = []
            placeStreets(player, (0, 1))
            placeStreets(player.game.players[1], (52, 53))
            agent.evaluate(agent.policy_net, [(board().boardStateGraph(player), player.globalStateTensor())])
        self.assertEqual(torch.bincount(seen[0]).tolist(), [140, 2, 2])

class TestStrategies(unittest.TestCase):
    def testSameSettings(self):
        agents = [agent for S in STRATEGIES for agent in networks(S(1)).values()]
        self.assertEqual(len({(a.BATCH_SIZE, a.GAMMA, a.TAU, a.LEARNING_RATE, a.EPS_DECAY, a.memory.memory.maxlen) for a in agents}), 1)

    def testTraining(self):
        for S in STRATEGIES:
            with self.subTest(S.__name__):
                random.seed(3)
                np.random.seed(3)
                torch.manual_seed(3)
                strategy = S(1)
                before = {name: [p.clone() for p in agent.policy_net.parameters()] for name, agent in networks(strategy).items()}
                controller = newController(strategy, RandomPlayer())
                with quiet():
                    for _ in range(2):
                        controller.playGameForTraining()
                        controller.reset()
                for name, agent in networks(strategy).items():
                    self.assertGreater(len(agent.memory), 0, name)
                    self.assertTrue(all(torch.isfinite(p).all() for p in agent.policy_net.parameters()), name)
                macro = strategy.macroDQN
                self.assertNotIn(0, {t.action for t in macro.memory.memory}, "PassTurn must not be saved")
                self.assertTrue(any((a != b).any() for a, b in zip(before["macroDQN"], macro.policy_net.parameters())))

class TestScripts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

    def testFoldersAreCreated(self):
        with quiet(), mock.patch.object(c.GameController.GameController, "playGameForTraining", return_value=[1, 0]):
            mainSaveWeights.trainAndSaveWeights(1, 1, ReinforcementLearningStrategyFf(1), RandomPlayer(), "new")
        self.assertTrue(os.path.exists("Weights/new/weights0-4000"))
        self.assertTrue(os.path.exists("csvFolder/new/results0.csv"))

    def testSelfTrainingAlwaysStartsFromTheInitialWeights(self):
        initial = ReinforcementLearningStrategyFfHier(1)
        with quiet(), mock.patch.object(c.GameController.GameController, "playGameForTraining", return_value=[1, 0]):
            initial.saveWeights("initial")
            mainSaveWeights.selfTrainAndSaveWeights(3, 1, ReinforcementLearningStrategyFfHier(1), "initial", "self")
        expected = torch.load("initial.pth")
        for seed in range(3):
            saved = torch.load(f"Weights/self/weights{seed}-4000.pth")
            self.assertTrue(all(torch.equal(saved[k], expected[k]) for k in expected), seed)

    def testTournamentReturnsTheWinningPlayer(self):
        random.seed(5)
        np.random.seed(5)
        controller = newController(RandomPlayer(), RandomPlayer())
        winners = set()
        for _ in range(15):
            controller.reset()
            winner, _, points = controller.playTurnamentGame()
            self.assertTrue(winner == 0 or points[winner - 1] >= 15)
            winners.add(winner)
        self.assertTrue({1, 2} <= winners)

if __name__ == '__main__':
    unittest.main()
