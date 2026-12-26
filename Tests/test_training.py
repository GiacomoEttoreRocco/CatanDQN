import contextlib
import csv
import io
import os
import random
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

import plots
import tournament
import train
from Catan.board import EDGES
from Catan.game import POINTS_TO_WIN, Move
from Catan.match import playGame
from Catan.strategies import RandomStrategy
from helpers import newGame, placeColonies, placeStreets
from RL.agent import Agent, Transition
from RL.networks import NETWORKS, FeedForward
from RL.state import HARBOR_IDS, PLACE_FEATURES, PLACES, RESOURCE_IDS, encode
from RL.strategy import createStrategy
from RL.td import TDStrategy

torch.set_num_threads(1) # it is faster with such small networks, and the test files can run together

VERSIONS = ("", "-hier")

def newAgent(nInputs, nChoices, eps=0):
    return Agent(lambda nOutputs: FeedForward(nOutputs, nInputs), range(nChoices), eps)

class TestAvailableMoves(unittest.TestCase):
    """The network gives the highest value to a move that is not available"""
    def setUp(self):
        self.agent = newAgent(2, 3)
        for network in (self.agent.policyNet, self.agent.targetNet):
            network[-1].load_state_dict({"weight": torch.zeros(3, 128), "bias": torch.tensor([1.0, 50.0, 7.0])})
        self.state = torch.zeros(1, 2)

    def testChoice(self):
        self.assertEqual(self.agent.step(self.state, [0, 2], 1), 2)
        self.agent.eps = 1
        self.assertEqual({self.agent.step(self.state, [0, 2], 1) for _ in range(50)}, {0, 2})

    def target(self, *transition):
        return self.agent.targets(Transition(*zip(transition))).item()

    def testTarget(self):
        self.assertAlmostEqual(self.target(self.state, 0, 2, self.state, [0, 2]), 2 + 0.99 * 7, places=4)

    def testTargetAtTheEndOfTheGame(self):
        self.assertAlmostEqual(self.target(self.state, 0, 100, self.state, []), 100, places=4)

class TestPendingMoves(unittest.TestCase):
    def setUp(self):
        self.agent = newAgent(2, 3)
        self.states = [torch.full((1, 2), float(i)) for i in range(3)]

    def testNextStateIsTheNextChoiceOfTheSamePlayer(self):
        self.agent.step(self.states[0], [0, 1], 1)
        self.agent.save(self.states[0], 0, 5, 1)
        self.agent.step(self.states[1], [1], 2) # another player with the same network
        self.assertEqual(len(self.agent.memory), 0)
        self.agent.step(self.states[2], [0, 2], 1)
        self.assertEqual(self.agent.memory[0], (self.states[0], 0, 5, self.states[2], [0, 2]))

    def testEndOfTheGame(self):
        for winnerId, expected in ((1, [[0]]), (2, [[]]), (None, [])): # won, lost, interrupted
            self.agent.memory.clear()
            self.agent.save(self.states[0], 0, 14, 1)
            self.agent.endGame(winnerId)
            self.assertEqual([transition.nextOptions for transition in self.agent.memory], expected)
            self.assertEqual(self.agent.pending, {})

class TestLearning(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)

    def testLearnsAKnownGame(self):
        # A corridor of 4 cells: move 0 goes back, 1 goes forward, 2 is never available. Only getting out is worth points
        agent = newAgent(4, 3, 1)
        agent.GAMMA = 0.5
        agent.TAU = 0.05
        cells = torch.eye(4)
        for _ in range(40):
            cell = 0
            while cell < 4:
                state = cells[[cell]]
                move = agent.step(state, [0, 1], 1)
                cell = cell + 1 if move == 1 else max(cell - 1, 0)
                agent.save(state, move, 10 if cell == 4 else 0, 1)
            agent.endGame(2) # nothing more after getting out
        with torch.no_grad():
            values = agent.policyNet(cells)
        for cell, expected in enumerate([1.25, 2.5, 5, 10]):
            self.assertAlmostEqual(values[cell, 1].item(), expected, delta=0.5)
            self.assertGreater(values[cell, 1].item(), values[cell, 0].item())

    def testWinningIsBetterThanWaiting(self):
        # With 14 points: move 0 waits and receives the score, move 1 wins
        agent = newAgent(2, 2, 1)
        agent.GAMMA = 0.95
        agent.TAU = 0.1
        state = torch.ones(1, 2)
        for _ in range(300):
            move = agent.step(state, [0, 1], 1)
            agent.save(state, move, 100 if move == 1 else 14, 1)
            if move == 1:
                agent.endGame(1)
        self.assertEqual(agent.greedyAction(state, [0, 1]), 1)

    def testEpsDecay(self):
        agent = newAgent(2, 2, 1)
        for _ in range(9000):
            agent.epsDecay()
        self.assertAlmostEqual(agent.eps, 0.999 ** 9000)
        for _ in range(1000):
            agent.epsDecay()
        self.assertEqual(agent.eps, 0)

class TestState(unittest.TestCase):
    def testPlaces(self):
        for _ in range(100):
            game = newGame()
            player, opponent = game.players
            game.board.robber = random.choice(game.board.tiles)
            placeColonies(player, 0, 20)
            placeColonies(opponent, 10, 53)
            game.placeCity(player, game.board.places[20])
            owners = {0: 1, 20: 2, 10: -1, 53: -1}
            places = encode(player)[0, :PLACES * PLACE_FEATURES].view(PLACES, -1).tolist()
            for place, features in zip(game.board.places, places):
                tiles = [tile for tile in place.tiles if tile.resource != "desert"]
                expected = [feature for tile in tiles for feature in (RESOURCE_IDS[tile.resource], tile.number, tile is game.board.robber)]
                expected += [0, 0, 0] * (3 - len(tiles))
                self.assertEqual(features, [owners.get(place.id, 0), *expected, HARBOR_IDS[place.harbor]])

    def testStreetsAndPlayer(self):
        game = newGame()
        player, opponent = game.players
        placeStreets(player, (0, 1), (1, 2))
        placeStreets(opponent, (52, 53))
        for person, amount in ((player, 2), (opponent, 3)):
            game.give(person, "crop", amount)
        player.usedKnights, player.boughtCards, player.pointCards = 1, 4, 3
        state = encode(player)[0, PLACES * PLACE_FEATURES:].tolist()
        streets = dict(zip(EDGES, state))
        self.assertEqual({edge: owner for edge, owner in streets.items() if owner != -1}, {(0, 1): 1, (1, 2): 1, (52, 53): 0})
        self.assertEqual(state[len(EDGES):], [3, 4, 1, 2, 0, 0, 0, 0, 3, 0])

class TestGraph(unittest.TestCase):
    """What arrives to the layers that work on the graph"""
    def edges(self, name):
        game = newGame()
        placeStreets(game.players[0], (2, 10))
        placeStreets(game.players[1], (52, 53))
        network = createStrategy(name).agents["macro"].policyNet
        with mock.patch.object(network.graphLayers[0], "forward", side_effect=lambda nodes, *edges: edges and seen.append(edges) or torch.zeros(len(nodes), 8)):
            seen = []
            network(torch.cat([encode(player) for player in game.players]))
        (index, values), = seen
        return dict(zip(map(tuple, index.t().tolist()), values.tolist()))

    def testStreetsInBothDirections(self):
        edges = self.edges("GNN")
        self.assertEqual(len(edges), 2 * 144)
        self.assertEqual({edge for edge, owner in edges.items() if owner == 1}, {(2, 10), (10, 2), (54 + 52, 54 + 53), (54 + 53, 54 + 52)})
        self.assertTrue(all(a // 54 == b // 54 for a, b in edges)) # the states of a batch don't mix

    def testRgcnUsesFreeStreets(self):
        edges = self.edges("RGCN")
        self.assertEqual([list(edges.values()).count(relation) for relation in range(3)], [2 * 140, 4, 4])

class TestGames(unittest.TestCase):
    """Two games of training for each kind of network"""
    def check(self, network):
        random.seed(3)
        torch.manual_seed(3)
        for version in VERSIONS:
            with self.subTest(network + version):
                strategy = createStrategy(network + version, eps=1)
                before = {agent: [p.clone() for p in agent.policyNet.parameters()] for agent in strategy.agents.values()}
                for _ in range(2):
                    playGame([strategy, RandomStrategy()])
                self.assertEqual(len(strategy.agents), 4 if version else 1)
                for kind, agent in strategy.agents.items():
                    self.assertGreater(len(agent.memory), 0, kind)
                    self.assertTrue(all(torch.isfinite(p).all() for p in agent.policyNet.parameters()), kind)
                macro = strategy.agents["macro"]
                self.assertFalse({Move.PassTurn, Move.RollDice} & {macro.choices[transition.action] for transition in macro.memory})
                self.assertTrue(any((a != b).any() for a, b in zip(before[macro], macro.policyNet.parameters())))

    def testFF(self):
        self.check("FF")

    def testGNN(self):
        self.check("GNN")

    def testRGCN(self):
        self.check("RGCN")

class TestStrategies(unittest.TestCase):
    def testRewardOfAWinWithAFreeStreet(self):
        """The game ends while the second street has still to be placed"""
        game = newGame()
        player = game.players[0]
        placeStreets(player, (0, 1), (1, 2), (2, 3), (3, 4))
        player.pointCards = POINTS_TO_WIN - 2
        strategy = createStrategy("FF-hier")
        for move, parameter in ((Move.UseRoadBuilding, None), (Move.FreeStreet, (4, 5))):
            player.cards[Move.UseRoadBuilding] = 1
            if move == Move.UseRoadBuilding:
                strategy.lastMove = ("state", move)
            game.play(move, parameter)
            strategy.moveDone(player)
        self.assertTrue(game.forced and game.winner is player)
        self.assertEqual(strategy.agents["macro"].pending, {1: ("state", Move.UseRoadBuilding, 100)})

    def testRewardGoesDownAfterTurn120(self):
        player = newGame().players[0]
        player.pointCards = 10
        strategy = createStrategy("FF")
        for turn, expected in ((0, 10), (120, 10), (121, 9.9), (220, 10 * 0.99 ** 100)):
            player.game.turn = turn
            self.assertAlmostEqual(strategy.reward(player), expected)

    def testSaveAndLoad(self):
        with tempfile.TemporaryDirectory() as folder:
            for name in (network + version for network in NETWORKS for version in VERSIONS):
                strategy = createStrategy(name)
                strategy.save(Path(folder, "weights.pth"))
                copy = createStrategy(str(Path(folder, "weights.pth")), eps=0.5)
                self.assertEqual((copy.name, copy.eps, list(copy.agents)), (name, 0.5, list(strategy.agents)))
                state = encode(newGame().players[0])
                for kind, agent in strategy.agents.items():
                    for network in ("policyNet", "targetNet"):
                        self.assertTrue(torch.equal(agent.policyNet(state), getattr(copy.agents[kind], network)(state)))

    def testUnknownName(self):
        with self.assertRaises(ValueError):
            createStrategy("FFF")

class TestScripts(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

    def train(self, *arguments):
        with contextlib.redirect_stdout(io.StringIO()):
            train.train(*arguments)

    def testResultsAndWeights(self):
        with mock.patch.object(train, "playGame", return_value=(mock.Mock(turn=130), [7, 5])):
            self.train(0, "FF", "random", "new", 1500)
        self.assertCountEqual(os.listdir("Weights/new"), ["weights0-1000.pth", "weights0-1500.pth"])
        with open("csvFolder/new/results0.csv", newline="") as file:
            self.assertEqual(list(csv.reader(file)), [["FF", "random", "turns"]] + [["7", "5", "130"]] * 1500)
        self.assertAlmostEqual(torch.get_num_threads(), 1)

    def testSelfTrainingAlwaysStartsFromTheInitialWeights(self):
        initial = createStrategy("FF-hier")
        initial.save("initial.pth")
        with mock.patch.object(train, "playGame", return_value=(mock.Mock(turn=1), [1, 0])) as played:
            for seed in range(3):
                self.train(seed, "initial.pth", "self", "self", 1)
        for (strategies, ), _ in played.call_args_list:
            self.assertIs(strategies[0], strategies[1])
            self.assertAlmostEqual(strategies[0].eps, 0.999 ** 2) # it is decreased for both players
        for seed in range(3):
            saved = createStrategy(f"Weights/self/weights{seed}-1.pth")
            for kind, agent in initial.agents.items():
                for a, b in zip(agent.policyNet.parameters(), saved.agents[kind].policyNet.parameters()):
                    self.assertTrue(torch.equal(a, b))

    def testTheSameSeedGivesTheSameResults(self):
        for name in ("first", "second"):
            self.train(1, "FF", "random", name, 2)
        self.assertEqual(Path("csvFolder/first/results1.csv").read_text(), Path("csvFolder/second/results1.csv").read_text())
        first, second = (createStrategy(f"Weights/{name}/weights1-2.pth").agents["macro"].policyNet.parameters() for name in ("first", "second"))
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(first, second)))

    def testTrainingOfTD(self):
        self.train(0, "TD", "self", "TD-self", 2)
        with open("csvFolder/TD-self/results0.csv", newline="") as file:
            header, *results = csv.reader(file)
        self.assertEqual((header, len(results)), (["TD", "TD", "turns"], 2))
        self.assertTrue(all(int(number) > 0 for result in results for number in result))
        self.assertIsInstance(createStrategy("Weights/TD-self/weights0-2.pth"), TDStrategy)

    def testTournament(self):
        self.assertEqual(sum(tournament.playCouple(["random", "heuristic"], 10)), 10)
        def firstWins(strategies):
            return mock.Mock(winner=mock.Mock(id=1 + [strategy.name for strategy in strategies].index("random"))), None
        with mock.patch.object(tournament, "playGame", side_effect=firstWins) as played:
            self.assertEqual(tournament.playCouple(["random", "heuristic"], 10), [10, 0])
        starters = [strategies[0].name for (strategies, ), _ in played.call_args_list]
        self.assertEqual(starters, ["random", "heuristic"] * 5)

    def testPlots(self):
        for seed, points in enumerate(([1, 3, 5, 7, 9], [3, 5, 7, 9, 11, 13])): # the second one has gone on longer
            Path(f"results{seed}.csv").write_text("FF,random,turns\n" + "".join(f"{point},0,{100 + seed}\n" for point in points))
        games, mean, low, high = plots.curves(plots.readResults("."), 2)
        self.assertEqual(games.tolist(), [2, 4, 5])
        self.assertEqual(mean.tolist(), [3, 7, 10])
        np.testing.assert_allclose((low, high), ([2.5, 6.5, 9.5], [3.5, 7.5, 10.5]))
        self.assertEqual(plots.readResults(".", 2).tolist(), [[100, 101]] * 5)
        with self.assertRaises(FileNotFoundError):
            plots.readResults("missing")
