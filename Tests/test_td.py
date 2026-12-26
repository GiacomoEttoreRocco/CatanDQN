import pickle
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

import torch

from Catan.game import POINTS_TO_WIN, Game, Move
from Catan.match import playGame, playMove
from Catan.strategies import HeuristicStrategy, RandomStrategy
from helpers import give, newGame, placeColonies, placeStreets, roll
from RL.position import POSITION_FEATURES, encodePosition, income, reachablePlaces
from RL.strategy import createStrategy
from RL.td import TDStrategy

torch.set_num_threads(1)

GAME_FEATURES = 13
SIDE_FEATURES = 36

def sides(player):
    """The parts of the position about the player and about the opponent"""
    features = [float(feature) for feature in encodePosition(player)][GAME_FEATURES:]
    return features[:SIDE_FEATURES], features[SIDE_FEATURES:]

def value(position):
    """Instead of a network: a player is more likely to win with more points, and a little less with more streets"""
    return position[:, GAME_FEATURES] - position[:, GAME_FEATURES + 1] / 100

class TestPosition(unittest.TestCase):
    def testTheOpponentSeesTheSameFromTheOtherSide(self):
        random.seed(4)
        for _ in range(3):
            game = Game()
            while game.winner is None:
                playMove(game, [HeuristicStrategy(), RandomStrategy()])
                first, second = game.players
                if not first.pointCards and not second.pointCards:
                    self.assertEqual(sides(first), sides(second)[::-1])
                self.assertEqual(len(encodePosition(first)), POSITION_FEATURES)

    def testHiddenCards(self):
        game = newGame()
        player, opponent = game.players
        positions = []
        for card in (Move.UseKnight, Move.UseMonopoly):
            opponent.cards = Counter([card])
            positions.append(encodePosition(player))
        opponent.cards, opponent.pointCards = Counter(), 1
        positions.append(encodePosition(player))
        self.assertEqual(positions[0], positions[1])
        self.assertEqual(positions[0], positions[2])
        self.assertNotEqual(encodePosition(opponent), encodePosition(player))
        opponent.pointCards = 0
        self.assertNotEqual(positions[0], encodePosition(player)) # they know how many they are

    def testIncome(self):
        game = newGame()
        player, opponent = game.players
        board = game.board
        placeColonies(player, 20, 22)
        placeColonies(opponent, 53)
        game.placeCity(player, board.places[20])
        for robber in board.tiles:
            board.robber = robber
            expected = Counter()
            for place, level in ((20, 2), (22, 1)):
                for tile in board.places[place].tiles:
                    if tile.number:
                        expected["blocked" if tile is robber else tile.resource] += level * (6 - abs(tile.number - 7)) / 10
            amounts = income(board.places, robber, frozenset(board.buildings.items()))[player.id]
            for kind, amount in zip(("wood", "clay", "crop", "sheep", "iron", "blocked"), amounts, strict=True):
                self.assertAlmostEqual(amount, expected[kind])

    def testReachablePlaces(self):
        game = newGame()
        board = game.board
        player, opponent = game.players
        def check(*expected):
            """expected are the places that count for the first and for the second player, with no streets, with one and with two"""
            reachable = reachablePlaces(board.places, frozenset(board.buildings.items()), tuple(board.streets.values()))
            values = [max((sum(tile.likelihood for tile in board.places[place].tiles) / 15 for place in places), default=0) for places in expected]
            self.assertEqual([*reachable[1], *reachable[2]], values)
        check([], [], [], [], [], [])
        placeColonies(player, 0)
        check([], [], [2, 7, 9], [], [], [])
        placeStreets(player, (0, 1), (1, 2))
        check([2], [3, 10], [4, 7, 9, 11], [], [], [])
        placeColonies(opponent, 3) # it takes the places next to it too, and can't be passed
        check([], [10], [7, 9, 11], [], [], [5, 10, 12])
        placeStreets(opponent, (2, 10), (2, 3))
        check([], [], [7, 9], [10], [9, 11], [5, 8, 12, 17, 19])

class TestChoice(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)
        self.strategy = TDStrategy()

    def testWins(self):
        for _ in range(10): # whatever the network says
            game = newGame()
            player = game.players[0]
            roll(game, 2)
            placeColonies(player, 0)
            player.pointCards = POINTS_TO_WIN - 2
            give(player, iron=4, crop=4, sheep=2)
            choices = game.choices()
            self.assertIn(Move.BuyCard, choices)
            self.assertEqual(TDStrategy().choose(player, choices), (Move.PlaceCity, 0))

    def testTheBestPosition(self):
        game = newGame()
        player = game.players[0]
        roll(game, 2)
        placeStreets(player, (0, 1))
        give(player, wood=1, clay=1, crop=1, sheep=1)
        with mock.patch.object(self.strategy, "estimate", side_effect=value):
            self.assertEqual(self.strategy.choose(player, game.choices())[0], Move.PlaceColony)
            give(player, wood=1, clay=1)
            game.play(Move.PlaceColony, 0)
            self.assertEqual(self.strategy.choose(player, game.choices()), (Move.PassTurn, None)) # the others are streets

    def testMeanOfTheOutcomes(self):
        game = newGame()
        player = game.players[0]
        roll(game, 2)
        give(player, iron=1, crop=1, sheep=1)
        with mock.patch.object(self.strategy, "estimate", side_effect=value):
            still, card = self.strategy.values(game, [(Move.PassTurn, None), (Move.BuyCard, None)]).tolist()
            self.assertEqual(still, 0)
            self.assertAlmostEqual(card, 5 / 25 / 15) # five cards out of 25 are worth a point
            player.pointCards = POINTS_TO_WIN - 1
            still, card = self.strategy.values(game, [(Move.PassTurn, None), (Move.BuyCard, None)]).tolist()
            self.assertAlmostEqual(still, 14 / 15, places=6)
            self.assertAlmostEqual(card, 5 / 25 + 20 / 25 * 14 / 15, places=6) # with one of the five the game is won

    def testDoesNotPeekNorChangeTheGame(self):
        for _ in range(2):
            game = Game()
            while game.winner is None and game.turn < 300:
                if random.random() < 0.05:
                    before = pickle.dumps(game)
                    choices = game.choices()
                    options = [(move, parameter) for move, parameters in choices.items() for parameter in parameters]
                    values = self.strategy.values(game, options)
                    self.strategy.choose(game.player, choices)
                    self.assertEqual(pickle.dumps(game), before)
                    # What the player can't know: the order of the deck and which cards the opponent has
                    other = game.copy()
                    opponent = next(person for person in other.players if person is not other.player)
                    unknown = [*other.deck, *opponent.hiddenCards().elements()]
                    random.shuffle(unknown)
                    hidden = opponent.hiddenCards().total()
                    opponent.newCards, opponent.pointCards = Counter(), 0
                    opponent.cards, other.deck = Counter(unknown[:hidden]), unknown[hidden:]
                    opponent.pointCards = opponent.cards.pop("point", 0)
                    torch.testing.assert_close(self.strategy.values(other, options), values)
                playMove(game, [HeuristicStrategy()] * 2)

class TestLearning(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        torch.manual_seed(0)

    def testTargets(self):
        strategy = TDStrategy()
        strategy.LAMBDA = 0.5
        values = torch.tensor([0.9, 0.4, 0.8])
        self.assertEqual(strategy.targets(values, True).tolist(), torch.tensor([(0.4 + 0.9) / 2, (0.8 + 1) / 2, 1]).tolist())
        self.assertEqual(strategy.targets(values, False).tolist(), torch.tensor([0.4, 0.4, 0]).tolist())
        strategy.LAMBDA = 1
        self.assertEqual(strategy.targets(values, True).tolist(), [1, 1, 1])

    def testEveryPlayerHasTheirOwnPositions(self):
        strategy = TDStrategy(eps=1)
        with mock.patch.object(strategy, "learn"):
            game, _ = playGame([strategy, strategy])
            self.assertEqual(len(strategy.memory), 2)
            results = {targets[-1].item() for _, targets in strategy.memory}
            self.assertEqual(results, {0, 1})
            for positions, targets in strategy.memory:
                self.assertEqual(positions.shape, (len(targets), POSITION_FEATURES))
            strategy.memory.clear()
            for winner, results in ((None, [0]), (game.players[0], [1]), (game.players[1], [0])):
                strategy.moveDone(game.players[0])
                strategy.endGame(winner)
                self.assertEqual(strategy.memory.pop()[1].tolist(), results)
                self.assertFalse(strategy.positions)

    def testOnlyWhileTraining(self):
        strategy = TDStrategy()
        before = [parameter.clone() for parameter in strategy.network.parameters()]
        strategy.moveDone(newGame().players[0])
        strategy.endGame(None)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(before, strategy.network.parameters())))

    def testLearnsWhoWins(self):
        """In a made up game in which who has more points always wins"""
        strategy = TDStrategy(eps=1)
        def examples():
            positions = torch.rand(3000, POSITION_FEATURES)
            return positions, (positions[:, GAME_FEATURES] > positions[:, GAME_FEATURES + SIDE_FEATURES]).float()
        strategy.memory.append(examples())
        for _ in range(20):
            strategy.learn()
        positions, targets = examples()
        self.assertGreater((strategy.estimate(positions).round() == targets).float().mean().item(), 0.9)

    def testEps(self):
        strategy = TDStrategy(eps=1)
        strategy.epsDecay()
        self.assertEqual(strategy.eps, strategy.EPS_DECAY)
        for _ in range(2000):
            strategy.epsDecay()
        self.assertEqual(strategy.eps, strategy.MIN_EPS)
        strategy.eps = 0
        strategy.epsDecay()
        self.assertEqual(strategy.eps, 0) # it stays out of the training

    def testSaveAndLoad(self):
        strategy = TDStrategy()
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder, "weights.pth"))
            strategy.save(path)
            copy = createStrategy(path, eps=0.5)
        self.assertEqual((type(copy), copy.name, copy.eps), (TDStrategy, "TD", 0.5))
        positions = torch.rand(5, POSITION_FEATURES)
        self.assertTrue(torch.equal(strategy.estimate(positions), copy.estimate(positions)))
        self.assertIsInstance(createStrategy("TD"), TDStrategy)
