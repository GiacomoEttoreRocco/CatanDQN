import contextlib
import io
import random
import unittest

import numpy as np

import Classes as c
from Classes.Board import dictCsvResources
from Classes.MoveTypes import TurnMoveTypes
from Classes.Strategy.EurPlayer import EuristicPlayer
from Classes.Strategy.RanPlayer import RandomPlayer
from Command import commands
from helpers import bank, board, give, newGame, newGameWithDesertOn, placeColony, placeStreets

class TestRobber(unittest.TestCase):
    def testBlocksProduction(self):
        game = newGame()
        player = game.players[0]
        # A place on the coast that touches a single tile, so that nothing else can produce
        place = next(p for p in board().places if len(p.touchedTiles) == 1 and board().tiles[p.touchedTiles[0]].resource != "desert")
        tile = board().tiles[place.touchedTiles[0]]
        placeColony(player, place.id)
        for robber, expected in ((tile.identificator, 0), ((tile.identificator + 1) % 19, 1)):
            board().robberTile = robber
            dice = commands.DiceProductionCommand(game)
            dice.dice = tile.number
            dice.execute()
            self.assertEqual(player.resources[tile.resource], expected)

    def testStealsOnlyFromTheTile(self):
        for thief, victim in ((0, 1), (1, 0)):
            game = newGame()
            placeColony(game.players[victim], 53) # tile 18
            give(game.players[victim], wood=5)
            commands.UseRobberCommand(game.players[thief], 0).execute()
            self.assertEqual(game.players[thief].resourceCount(), 0)
            commands.UseRobberCommand(game.players[thief], 18).execute()
            self.assertEqual(game.players[thief].resourceCount(), 1)
            self.assertEqual(game.players[victim].resourceCount(), 4)

class TestCards(unittest.TestCase):
    def testOneCardPerTurn(self):
        cards = {"unusedKnights": (commands.UseKnightCommand, 0), "monopolyCard": (commands.UseMonopolyCardCommand, "wood"),
                 "yearOfPlentyCard": (commands.UseYearOfPlentyCardCommand, ("wood", "clay")), "roadBuildingCard": (commands.UseRoadBuildingCardCommand, (21, 22))}
        cardMoves = {TurnMoveTypes.UseKnight.value, TurnMoveTypes.UseMonopolyCard.value, TurnMoveTypes.UseRoadBuildingCard.value, TurnMoveTypes.UseYearOfPlentyCard.value}
        for name, (command, parameter) in cards.items():
            with self.subTest(name):
                player = newGame().players[0]
                placeColony(player, 20)
                placeStreets(player, (20, 21))
                for other in cards:
                    setattr(player, other, 2)
                self.assertEqual(cardMoves & set(player.availableTurnActionsId()), cardMoves)
                card = command(player, parameter)
                card.execute()
                self.assertFalse(cardMoves & set(player.availableTurnActionsId()))
                card.undo()
                self.assertEqual(getattr(player, name), 2)
                self.assertEqual(cardMoves & set(player.availableTurnActionsId()), cardMoves)
                card.redo()
                commands.PassTurnCommand(player).execute()
                self.assertFalse(player.turnCardUsed)

    def testRoadBuildingPlacesTwoStreets(self):
        for _ in range(50):
            player = newGame().players[0]
            placeStreets(player, (20, 21))
            player.roadBuildingCard = 1
            card = commands.UseRoadBuildingCardCommand(player, (21, 22))
            card.execute()
            self.assertEqual(player.nStreets, 3)
            self.assertEqual(len(set(player.ownedStreets)), 3)
            self.assertEqual({e for e, owner in board().edges.items() if owner == player.id}, set(player.ownedStreets))
            after = list(player.ownedStreets)
            card.undo()
            self.assertEqual(player.ownedStreets, [(20, 21)])
            card.redo()
            self.assertEqual(player.ownedStreets, after)

    def testRoadBuildingAssignsLongestStreet(self):
        player = newGame().players[0]
        placeStreets(player, (0, 1), (1, 2), (2, 3), (3, 4))
        player.roadBuildingCard = 1
        commands.UseRoadBuildingCardCommand(player, (4, 5)).execute()
        self.assertEqual(player.game.longestStreetOwner, player)
        self.assertEqual(player._victoryPoints, 2)

    def testMonopoly(self):
        game = newGame(4)
        for player in game.players[1:]:
            give(player, crop=1, iron=2)
        commands.UseMonopolyCardCommand(game.players[0], "iron").execute()
        self.assertEqual(game.players[0].resources["iron"], 6)
        for player in game.players[1:]:
            self.assertEqual((player.resources["iron"], player.resources["crop"]), (0, 1))

    def testYearOfPlenty(self):
        player = newGame().players[0]
        bank().resources["iron"] = 1
        commands.UseYearOfPlentyCardCommand(player, ("iron", "iron")).execute()
        self.assertEqual((player.resources["iron"], bank().resources["iron"]), (1, 0))

    def testLargestArmy(self):
        game = newGame(3)
        first, second, _ = game.players
        for _ in range(2):
            commands.UseKnightCommand(first, 1).execute()
        self.assertEqual((game.largestArmyPlayer.id, first._victoryPoints), (0, 0))
        commands.UseKnightCommand(first, 1).execute()
        self.assertEqual((game.largestArmyPlayer.id, first._victoryPoints), (1, 2))
        for _ in range(4):
            commands.UseKnightCommand(second, 1).execute()
        self.assertEqual((game.largestArmyPlayer.id, first._victoryPoints, second._victoryPoints), (2, 0, 2))

class TestBank(unittest.TestCase):
    def testResourceToAsk(self):
        player = newGame().players[0]
        for harbors, expected in (([], 4), (["3:1"], 3), (["2:1 wood"], 2), (["2:1 clay"], 4)):
            player.ownedHarbors = harbors
            self.assertEqual(bank().resourceToAsk(player, "wood"), expected)

    def testTrade(self):
        player = newGame().players[0]
        give(player, wood=4)
        commands.TradeBankCommand(player, ("crop", "wood")).execute()
        self.assertEqual((player.resources["wood"], player.resources["crop"]), (0, 1))
        self.assertEqual((bank().resources["wood"], bank().resources["crop"]), (19, 18))

    def testNoTradeForMissingResources(self):
        player = newGame().players[0]
        give(player, wood=4)
        bank().resources["iron"] = 0
        self.assertEqual({take for take, _ in player.calculatePossibleTrades()}, {"clay", "crop", "sheep"})
        for resource in ("clay", "crop", "sheep"):
            bank().resources[resource] = 0
        self.assertNotIn(TurnMoveTypes.TradeBank.value, player.availableTurnActionsId())

class TestVictoryPoints(unittest.TestCase):
    def testColonyAndCity(self):
        player = newGame().players[0]
        colony = commands.PlaceInitialColonyCommand(player, board().places[0])
        colony.execute()
        self.assertEqual(player._victoryPoints, 1)
        give(player, crop=2, iron=3)
        city = commands.PlaceCityCommand(player, board().places[0])
        city.execute()
        self.assertEqual((player._victoryPoints, player.resourceCount()), (2, 0))
        city.undo()
        colony.undo()
        self.assertEqual((player._victoryPoints, player.resourceCount()), (0, 5))

    def testHeuristicCityNextToTheDesert(self):
        player = newGameWithDesertOn(0).players[0]
        placeColony(player, 0) # it touches only the desert
        self.assertEqual(EuristicPlayer().euristicPlaceCity(player).id, 0)

class TestBoard(unittest.TestCase):
    def testNineHarbors(self):
        for _ in range(500):
            newGame()
            places = [p for p in board().places if p.harbor != ""]
            self.assertEqual(len(places), 18)
            self.assertEqual(sorted(p.harbor for p in places), sorted(2 * board().graph.harbors))

    def testStateDescribesTheRealTiles(self):
        for _ in range(100):
            player = newGame().players[0]
            board().robberTile = random.randrange(19)
            state = board().placesStateTensor(player).tolist()
            for place in board().places:
                tiles = [board().tiles[t] for t in place.touchedTiles if board().tiles[t].resource != "desert"]
                expected = [[dictCsvResources[t.resource], t.number, int(t.identificator == board().robberTile)] for t in tiles]
                expected += [[0, 0, 0]] * (3 - len(tiles))
                self.assertEqual([state[place.id][i:i+3] for i in (1, 4, 7)], expected)

class TestWholeGames(unittest.TestCase):
    def testInvariants(self):
        random.seed(1)
        np.random.seed(1)
        execute = c.GameController.GameController.executeWithDeltaReward
        def checked(controller, *args):
            execute(controller, *args)
            self.check(controller.game)
        c.GameController.GameController.executeWithDeltaReward = checked
        self.addCleanup(setattr, c.GameController.GameController, "executeWithDeltaReward", execute)
        board().reset()
        bank().reset()
        controller = c.GameController.GameController([RandomPlayer(), EuristicPlayer()], 0)
        for _ in range(12):
            with contextlib.redirect_stdout(io.StringIO()):
                controller.playGame()
            controller.reset()

    def check(self, game):
        for resource, left in bank().resources.items():
            owned = [p.resources[resource] for p in game.players]
            self.assertTrue(min(owned + [left]) >= 0)
            self.assertEqual(left + sum(owned), 19)
        for p in game.players:
            streets = [e for e, owner in board().edges.items() if owner == p.id]
            self.assertEqual(sorted(streets), sorted(p.ownedStreets))
            self.assertEqual(p.nStreets, len(streets))
            places = [x for x in board().places if x.owner == p.id]
            self.assertEqual((p.nColonies, p.nCities), (sum(x.isColony for x in places), sum(x.isCity for x in places)))
            points = p.nColonies + 2 * p.nCities + p.victoryPointsCards
            points += 2 * (game.longestStreetOwner == p) + 2 * (game.largestArmyPlayer == p)
            self.assertEqual(p._victoryPoints, points)
        if game.longestStreetOwner.id != 0:
            self.assertEqual(game.longestStreetLength, max(p.longestStreet() for p in game.players))

if __name__ == '__main__':
    unittest.main()
