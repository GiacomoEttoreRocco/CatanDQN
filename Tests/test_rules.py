import pickle
import random
import unittest
from collections import Counter

from Catan.board import HARBORS, NUMBERS, RESOURCES, TILE_RESOURCES
from Catan.dice import BalancedDice
from Catan.game import CARDS, POINT_CARD, POINTS_TO_WIN, Game, Move
from Catan.match import playGame, playMove
from Catan.strategies import HeuristicStrategy, RandomStrategy
from helpers import give, newGame, newGameWithDesertOn, placeColonies, placeStreets, roll

class TestBoard(unittest.TestCase):
    def testTilesAndNumbers(self):
        for _ in range(50):
            board = Game().board
            self.assertCountEqual([tile.resource for tile in board.tiles], TILE_RESOURCES)
            self.assertCountEqual([tile.number for tile in board.tiles if tile.number], NUMBERS)
            self.assertEqual((board.robber.resource, board.robber.number), ("desert", None))

    def testNineHarbors(self):
        for _ in range(200):
            places = [place for place in Game().board.places if place.harbor]
            self.assertEqual(len(places), 18) # two for each harbor: no place has more than one
            self.assertCountEqual([place.harbor for place in places], 2 * HARBORS)

class TestInitialPositions(unittest.TestCase):
    def testOrderAndResources(self):
        game = Game(3)
        order = []
        while game.forced:
            player, moves = game.player, game.choices()
            (move, options), = moves.items()
            game.play(move, random.choice(options))
            order.append((player.id, move))
            if move == Move.InitialStreet:
                self.assertIn(player.colonies[-1].id, player.streets[-1])
        self.assertEqual(order, [(id, move) for id in (1, 2, 3, 3, 2, 1) for move in (Move.InitialColony, Move.InitialStreet)])
        for player in game.players: # only the second colony gives resources
            expected = Counter(tile.resource for tile in player.colonies[1].tiles if tile.resource != "desert")
            self.assertEqual(+Counter(player.resources), expected)

    def testTheFirstPlayerRollsToo(self):
        game = newGame()
        self.assertEqual((game.player.id, game.turn, game.choices()), (1, 0, {Move.RollDice: [None]}))
        roll(game, 2)
        self.assertNotIn(Move.RollDice, game.choices())
        game.play(Move.PassTurn)
        self.assertEqual((game.player.id, game.turn, game.choices()), (2, 1, {Move.RollDice: [None]}))

class TestDice(unittest.TestCase):
    def testTheDeckIsShuffledWhenItIsAboutToFinish(self):
        dice = BalancedDice(2)
        left = []
        for i in range(30):
            dice.roll(1 + i % 2)
            left.append(dice.deck.total())
        self.assertEqual(left, [*range(35, 12, -1), *range(36, 29, -1)])

    def testARecentTotalIsLessLikely(self):
        dice = BalancedDice(2)
        weights = []
        for times in range(4):
            dice.recent = (8, ) * times
            weights.append(round(dice.weights(1)[8], 2))
        self.assertEqual(weights, [5, 3.3, 1.6, 0])

    def testSevensAreShared(self):
        random.seed(0)
        differences, sevens = [], 0
        for _ in range(100):
            dice = BalancedDice(2)
            for i in range(120):
                dice.roll(1 + i % 2)
            differences.append(abs(dice.sevens[1] - dice.sevens[2]))
            sevens += dice.sevens.total()
        self.assertLess(sum(differences) / 100, 2) # with normal dice it is more than 3
        self.assertAlmostEqual(sevens / 12000, 1 / 6, delta=0.02)

    def testSevenForWhoRolledMoreOfThem(self):
        dice = BalancedDice(2)
        dice.sevens.update({1: 3, 2: 1})
        self.assertEqual((dice.sevenFactor(1), dice.sevenFactor(2)), (0.5, 1.5))

    def testSevenAfterAStreak(self):
        dice = BalancedDice(2)
        dice.sevens.update({1: 3, 2: 3})
        dice.streakPlayer, dice.streak = 1, 2
        self.assertAlmostEqual(dice.sevenFactor(1), 0.2)
        self.assertAlmostEqual(dice.sevenFactor(2), 1.8)

class TestRobber(unittest.TestCase):
    def testBlocksProduction(self):
        game = newGame()
        player = game.players[0]
        # A place on the coast that touches a single tile, so that nothing else can produce
        place = next(place for place in game.board.places if len(place.tiles) == 1 and place.tiles[0].resource != "desert")
        tile = place.tiles[0]
        placeColonies(player, place.id)
        for robber, expected in ((tile.id, 0), ((tile.id + 1) % 19, 1)):
            game.board.robber = game.board.tiles[robber]
            game.produce(tile.number)
            self.assertEqual(player.resources[tile.resource], expected)

    def testStealsOnlyFromTheTile(self):
        for thief, victim in ((0, 1), (1, 0)):
            game = newGame()
            thief, victim = game.players[thief], game.players[victim]
            placeColonies(victim, 53, 51, 49) # the first two are on tile 18
            give(victim, wood=5)
            game.moveRobber(thief, game.board.tiles[0])
            self.assertEqual((thief.resourceCount(), victim.resourceCount()), (0, 5))
            game.moveRobber(thief, game.board.tiles[18])
            self.assertEqual((thief.resourceCount(), victim.resourceCount()), (1, 4))

    def testMustMove(self):
        game = newGameWithDesertOn(9)
        roll(game, 7)
        self.assertEqual(game.choices(), {Move.MoveRobber: [tile for tile in range(19) if tile != 9]})
        game.play(Move.MoveRobber, 4)
        self.assertIs(game.board.robber, game.board.tiles[4])
        self.assertIn(Move.PassTurn, game.choices()) # the turn goes on

    def testFriendly(self):
        game = newGameWithDesertOn(9)
        thief, victim = game.players
        everywhere = [tile for tile in range(19) if tile != 9]
        placeColonies(thief, 0) # tile 0
        placeColonies(victim, 53) # tile 18
        game.placeCity(victim, game.board.places[53])
        victim.pointCards = 5 # the opponents don't see them
        self.assertEqual(game.robberTiles(thief), everywhere[:-1])
        self.assertEqual(game.robberTiles(victim), everywhere[1:])
        placeColonies(victim, 47) # tile 16, the third point
        self.assertEqual(game.robberTiles(thief), everywhere)

    def testDoesNotStealFromWhoIsProtected(self):
        for _ in range(20):
            game = newGame(3)
            thief, protected, victim = game.players
            placeColonies(protected, 53)
            placeColonies(victim, 51, 47, 45)
            give(protected, wood=5)
            give(victim, iron=1)
            game.moveRobber(thief, game.board.tiles[18])
            self.assertEqual((thief.resources["iron"], thief.resources["wood"]), (1, 0))

class TestDiscard(unittest.TestCase):
    def testHalfOfTheCardsFromTen(self):
        for cards, expected in ((9, 0), (10, 5), (11, 5), (15, 7)):
            game = newGame()
            player = game.players[1] # it also happens in the turn of the opponent
            give(player, wood=cards - 4, iron=4)
            roll(game, 7)
            discarded = 0
            while Move.Discard in game.choices():
                self.assertIs(game.player, player)
                game.play(Move.Discard, random.choice(game.choices()[Move.Discard]))
                discarded += 1
            self.assertEqual((discarded, player.resourceCount()), (expected, cards - expected))
            self.assertEqual((game.player.id, list(game.choices())), (1, [Move.MoveRobber]))

    def testOnlyWithASeven(self):
        game = newGame()
        give(game.players[0], wood=15)
        roll(game, 6)
        self.assertIn(Move.PassTurn, game.choices())

class TestCards(unittest.TestCase):
    def testDeck(self):
        game = newGame()
        self.assertEqual(Counter(game.deck), {Move.UseKnight: 14, POINT_CARD: 5, Move.UseMonopoly: 2, Move.UseRoadBuilding: 2, Move.UseYearOfPlenty: 2})
        player = game.players[0]
        roll(game, 2)
        for _ in range(25):
            give(player, iron=1, crop=1, sheep=1)
            game.play(Move.BuyCard)
        give(player, iron=1, crop=1, sheep=1)
        self.assertNotIn(Move.BuyCard, game.choices())
        self.assertEqual((player.points, player.visiblePoints), (5, 0))

    def testNotInTheTurnItIsBought(self):
        game = newGame()
        player = game.players[0]
        game.deck[-1] = Move.UseMonopoly # the first one to be drawn
        roll(game, 2)
        give(player, iron=1, crop=1, sheep=1)
        game.play(Move.BuyCard)
        self.assertNotIn(Move.UseMonopoly, game.choices())
        for _ in range(2):
            game.play(Move.PassTurn)
        self.assertIn(Move.UseMonopoly, game.choices())

    def testOneCardPerTurn(self):
        cards = {Move.UseKnight: None, Move.UseMonopoly: "wood", Move.UseYearOfPlenty: ("wood", "clay"), Move.UseRoadBuilding: None}
        for card, parameter in cards.items():
            for beforeTheDice in (True, False):
                with self.subTest(card, beforeTheDice=beforeTheDice):
                    game = newGame()
                    player = game.players[0]
                    placeColonies(player, 20)
                    placeStreets(player, (20, 21))
                    player.cards.update(dict.fromkeys(cards, 2))
                    if not beforeTheDice:
                        roll(game, 2)
                    self.assertLessEqual(set(cards), set(game.choices()))
                    game.play(card, parameter)
                    while game.forced: # the robber or the streets
                        (move, options), = game.choices().items()
                        game.play(move, options[0])
                    self.assertFalse(set(cards) & set(game.choices()))
                    self.assertEqual(Move.RollDice in game.choices(), beforeTheDice)
                    self.assertEqual(player.cards[card], 1)
                    for _ in range(2):
                        game.play(Move.PassTurn)
                    self.assertLessEqual(set(cards), set(game.choices()))

    def testRoadBuildingPlacesTwoStreets(self):
        for _ in range(50):
            game = newGame()
            player = game.players[0]
            placeStreets(player, (20, 21))
            player.cards[Move.UseRoadBuilding] = 1
            game.play(Move.UseRoadBuilding)
            for _ in range(2):
                self.assertEqual(list(game.choices()), [Move.FreeStreet])
                game.play(Move.FreeStreet, random.choice(game.choices()[Move.FreeStreet]))
            self.assertFalse(game.forced)
            self.assertEqual(len(set(player.streets)), 3)
            self.assertCountEqual([edge for edge, owner in game.board.streets.items() if owner == player.id], player.streets)

    def testRoadBuildingWithRoomForOneStreet(self):
        game = newGame()
        player, opponent = game.players
        placeStreets(player, (0, 1))
        placeStreets(opponent, (1, 2), (7, 8), (8, 9))
        player.cards[Move.UseRoadBuilding] = 1
        game.play(Move.UseRoadBuilding)
        self.assertEqual(game.choices(), {Move.FreeStreet: [(0, 8)]})
        game.play(Move.FreeStreet, (0, 8))
        self.assertEqual(game.choices(), {Move.RollDice: [None]})

    def testRoadBuildingAssignsLongestStreet(self):
        game = newGame()
        player = game.players[0]
        placeStreets(player, (0, 1), (1, 2), (2, 3), (3, 4))
        player.cards[Move.UseRoadBuilding] = 1
        game.play(Move.UseRoadBuilding)
        game.play(Move.FreeStreet, (4, 5))
        self.assertIs(game.longestStreetOwner, player)
        self.assertEqual(player.points, 2)

    def testMonopoly(self):
        game = newGame(4)
        for player in game.players[1:]:
            give(player, crop=1, iron=2)
        game.players[0].cards[Move.UseMonopoly] = 1
        game.play(Move.UseMonopoly, "iron")
        self.assertEqual(game.players[0].resources["iron"], 6)
        for player in game.players[1:]:
            self.assertEqual((player.resources["iron"], player.resources["crop"]), (0, 1))

    def testYearOfPlenty(self):
        game = newGame()
        player = game.players[0]
        player.cards[Move.UseYearOfPlenty] = 1
        self.assertEqual(len(game.choices()[Move.UseYearOfPlenty]), 15)
        game.bank["iron"] = 1
        self.assertEqual(set(RESOURCES) - {a for a, b in game.choices()[Move.UseYearOfPlenty] if a == b}, {"iron"})
        game.play(Move.UseYearOfPlenty, ("sheep", "iron"))
        self.assertEqual((player.resources["sheep"], player.resources["iron"], game.bank["iron"]), (1, 1, 0))

    def testLargestArmy(self):
        game = newGame(3)
        first, second, _ = game.players
        def useKnights(player, amount):
            for _ in range(amount):
                game.currentPlayer, player.cardUsed = player, False
                player.cards[Move.UseKnight] += 1
                game.play(Move.UseKnight)
                self.assertEqual(list(game.choices()), [Move.MoveRobber])
                game.play(Move.MoveRobber, game.choices()[Move.MoveRobber][0])
        useKnights(first, 2)
        self.assertEqual((game.largestArmyOwner, first.points), (None, 0))
        useKnights(first, 1)
        self.assertEqual((game.largestArmyOwner, first.points), (first, 2))
        useKnights(second, 3)
        self.assertEqual((game.largestArmyOwner, first.points, second.points), (first, 2, 0)) # a tie is not enough
        useKnights(second, 1)
        self.assertEqual((game.largestArmyOwner, first.points, second.points), (second, 0, 2))

class TestBank(unittest.TestCase):
    def testTradePrice(self):
        player = newGame().players[0]
        for harbors, expected in ((set(), 4), ({"3:1"}, 3), ({"wood"}, 2), ({"clay"}, 4), ({"3:1", "wood"}, 2)):
            player.harbors = harbors
            self.assertEqual(player.tradePrice("wood"), expected)

    def testTrade(self):
        game = newGame()
        player = game.players[0]
        roll(game, 2)
        give(player, wood=4)
        self.assertEqual(game.choices()[Move.TradeBank], [(take, "wood") for take in RESOURCES if take != "wood"])
        game.play(Move.TradeBank, ("crop", "wood"))
        self.assertEqual((player.resources["wood"], player.resources["crop"]), (0, 1))
        self.assertEqual((game.bank["wood"], game.bank["crop"]), (19, 18))

    def testNoTradeForMissingResources(self):
        game = newGame()
        player = game.players[0]
        roll(game, 2)
        give(player, wood=4)
        game.bank["iron"] = 0
        self.assertEqual({take for take, _ in game.choices()[Move.TradeBank]}, {"clay", "crop", "sheep"})
        game.bank.update(clay=0, crop=0, sheep=0)
        self.assertNotIn(Move.TradeBank, game.choices())

    def testProductionWithoutEnoughResources(self):
        for colonies, left, expected in (([(0, 2), (9, )], 3, (2, 1)), # there are enough
                                         ([(0, 2), (9, )], 2, (0, 0)), # there aren't for everybody
                                         ([(0, 2), ()], 1, (1, 0))): # they are all for the same player
            game = newGame()
            while game.board.tiles[0].resource == "desert":
                game = newGame()
            tile = game.board.tiles[0]
            for other in game.board.tiles[1:]: # only the first tile produces
                other.number = None
            for player, places in zip(game.players, colonies):
                placeColonies(player, *places)
            game.bank[tile.resource] = left
            game.produce(tile.number)
            self.assertEqual(tuple(player.resourceCount() for player in game.players), expected)
            self.assertEqual(game.bank[tile.resource], left - sum(expected))

class TestPoints(unittest.TestCase):
    def testColonyAndCity(self):
        game = newGame()
        player = game.players[0]
        roll(game, 2)
        placeStreets(player, (0, 1))
        give(player, wood=1, clay=1, crop=3, sheep=1, iron=3)
        self.assertEqual(game.choices()[Move.PlaceColony], [0, 1])
        game.play(Move.PlaceColony, 0)
        self.assertEqual(player.points, 1)
        self.assertNotIn(Move.PlaceColony, game.choices())
        self.assertEqual(game.choices()[Move.PlaceCity], [0])
        game.play(Move.PlaceCity, 0)
        self.assertEqual((player.points, player.resourceCount(), player.colonies, player.cities), (2, 0, [], [game.board.places[0]]))

    def testNobodyWinsInTheTurnOfTheOpponent(self):
        game = newGame()
        game.players[1].pointCards = POINTS_TO_WIN
        self.assertIsNone(game.winner)
        game.play(Move.PassTurn)
        self.assertIs(game.winner, game.players[1])

    def testHeuristicCityNextToTheDesert(self):
        player = newGameWithDesertOn(0).players[0]
        placeColonies(player, 0) # it touches only the desert
        self.assertEqual(HeuristicStrategy().chooseParameter(player, Move.PlaceCity, player.possibleCities()), 0)

class TestOutcomes(unittest.TestCase):
    """What a player expects from a move with something random"""
    def testDice(self):
        game = newGame()
        self.assertEqual(game.outcomes(Move.RollDice), {total: (6 - abs(total - 7)) / 36 for total in range(2, 13)})
        game.dice.recent = (8, ) * 3 # it can't come up again
        self.assertEqual(game.outcomes(Move.RollDice)[7], 6 / 31)
        self.assertNotIn(8, game.outcomes(Move.RollDice))

    def testTheCardsOfTheOpponentCouldStillBeInTheDeck(self):
        game = newGame()
        player, opponent = game.players
        self.assertEqual(game.outcomes(Move.BuyCard)[Move.UseKnight], 14 / 25)
        game.deck = [Move.UseKnight]
        player.cards[Move.UseRoadBuilding] = 1 # they know their own ones
        opponent.cards[Move.UseMonopoly] = opponent.newCards[Move.UseKnight] = opponent.pointCards = 1
        self.assertEqual(game.outcomes(Move.BuyCard), {Move.UseKnight: 0.5, Move.UseMonopoly: 0.25, POINT_CARD: 0.25})

    def testRobber(self):
        game = newGame(3)
        _, second, third = game.players
        placeColonies(second, 53, 47, 0)
        give(second, wood=3, iron=1)
        self.assertEqual(game.outcomes(Move.MoveRobber, 18), {(2, "wood"): 0.75, (2, "iron"): 0.25})
        self.assertEqual(game.outcomes(Move.MoveRobber, 9), {None: 1}) # there is nobody there
        placeColonies(third, 51)
        give(third, sheep=6)
        self.assertEqual(game.outcomes(Move.MoveRobber, 18), {(2, "wood"): 0.75, (2, "iron"): 0.25}) # the third player is protected
        placeColonies(third, 20, 22)
        self.assertEqual(game.outcomes(Move.MoveRobber, 18), {(2, "wood"): 0.375, (2, "iron"): 0.125, (3, "sheep"): 0.5})

    def testTheyCanBeImposed(self):
        random.seed(2)
        tried = Counter()
        for _ in range(3):
            game = Game()
            while game.winner is None:
                for move in {Move.RollDice, Move.BuyCard, Move.MoveRobber} & set(game.choices()):
                    parameter = random.choice(game.choices()[move])
                    outcomes = game.outcomes(move, parameter)
                    self.assertAlmostEqual(sum(outcomes.values()), 1)
                    for outcome in outcomes:
                        after = game.copy()
                        player = after.player
                        after.play(move, parameter, outcome)
                        before = game.player
                        if move == Move.RollDice:
                            self.assertEqual(after.lastRoll, outcome)
                        elif move == Move.BuyCard:
                            self.assertEqual(player.hiddenCards() - before.hiddenCards(), Counter([outcome]))
                        else:
                            self.assertEqual(Counter(player.resources) - Counter(before.resources), Counter([outcome[1]] if outcome else []))
                        tried[move, outcome is None] += 1
                playMove(game, [HeuristicStrategy()] * 2)
        self.assertEqual(set(tried), {(Move.RollDice, False), (Move.BuyCard, False), (Move.MoveRobber, False), (Move.MoveRobber, True)})

    def testTheyAreWhatReallyHappens(self):
        random.seed(0)
        game = newGame()
        thief, victim = game.players
        placeColonies(victim, 53, 47, 0)
        give(victim, wood=3, iron=1)
        game.dice.recent = (6, 6, 9)
        for move, parameter in ((Move.RollDice, None), (Move.BuyCard, None), (Move.MoveRobber, 18)):
            happened = Counter()
            for _ in range(4000):
                after = game.copy()
                after.deck = random.sample(after.deck, len(after.deck))
                player = after.player
                give(player, iron=1, crop=1, sheep=1)
                before = Counter(player.resources)
                after.play(move, parameter)
                happened[after.lastRoll if move == Move.RollDice else (2, *(Counter(player.resources) - before)) if move == Move.MoveRobber
                         else next(iter(player.hiddenCards()))] += 1
            outcomes = game.outcomes(move, parameter)
            self.assertEqual(set(happened), set(outcomes))
            for outcome, probability in outcomes.items():
                self.assertAlmostEqual(happened[outcome] / 4000, probability, delta=0.03)

class TestCopies(unittest.TestCase):
    def testACopyGoesOnAsTheOriginal(self):
        for nPlayers in (2, 3):
            strategies = [HeuristicStrategy()] * nPlayers
            random.seed(nPlayers)
            game = Game(nPlayers)
            for moves in (0, 5, 150, 150): # from different moments: during the initial positions, with cards and so on
                for _ in range(moves):
                    playMove(game, strategies)
                before = pickle.dumps(game)
                ends = []
                for other in (game.copy(), pickle.loads(before)):
                    random.seed(9)
                    while other.winner is None:
                        playMove(other, strategies)
                    self.assertIs(other.winner.game, other)
                    ends.append((other.turn, [(player.points, player.resources, player.streets) for player in other.players]))
                self.assertEqual(*ends)
                self.assertEqual(pickle.dumps(game), before) # the original has not changed

class TestWholeGames(unittest.TestCase):
    def testInvariants(self):
        random.seed(1)
        for nPlayers, games in ((2, 12), (3, 2), (4, 2)):
            strategies = [RandomStrategy(), HeuristicStrategy(), RandomStrategy(), HeuristicStrategy()][:nPlayers]
            for _ in range(games):
                game = Game(nPlayers)
                while game.winner is None and game.turn < 500:
                    _, move, _ = playMove(game, strategies)
                    self.check(game)
                    if move in (Move.PlaceStreet, Move.FreeStreet, Move.PlaceColony):
                        self.checkLongestStreet(game)

    def check(self, game):
        for resource, left in game.bank.items():
            owned = [player.resources[resource] for player in game.players]
            self.assertGreaterEqual(min(owned + [left]), 0)
            self.assertEqual(left + sum(owned), 19)
        self.assertEqual(len(game.board.buildings), sum(len(player.colonies) + len(player.cities) for player in game.players))
        for player in game.players:
            self.assertCountEqual([edge for edge, owner in game.board.streets.items() if owner == player.id], player.streets)
            for level, places in ((1, player.colonies), (2, player.cities)):
                self.assertCountEqual([game.board.places[id] for id, building in game.board.buildings.items() if building == (player.id, level)], places)
            self.assertTrue(len(player.streets) <= 15 and len(player.colonies) <= 5 and len(player.cities) <= 4)
            self.assertEqual(player.harbors, {place.harbor for place in player.colonies + player.cities if place.harbor})
        cards = sum((player.cards + player.newCards for player in game.players), Counter({POINT_CARD: sum(player.pointCards for player in game.players)}))
        cards[Move.UseKnight] += sum(player.usedKnights for player in game.players)
        for card, amount in {**CARDS, POINT_CARD: 5}.items():
            self.assertLessEqual(cards[card] + game.deck.count(card), amount)
        self.assertEqual(sum(player.boughtCards for player in game.players), 25 - len(game.deck))

    def checkLongestStreet(self, game):
        lengths = {player: player.longestStreet() for player in game.players}
        self.assertEqual([player.streetLength for player in game.players], list(lengths.values()))
        longest = max(lengths.values())
        if game.longestStreetOwner:
            self.assertEqual((lengths[game.longestStreetOwner], game.longestStreetLength), (longest, longest))
        else: # nobody has a street that is long enough, or there is a tie
            self.assertTrue(longest < 5 or list(lengths.values()).count(longest) > 1)

    def testPlayGame(self):
        random.seed(5)
        winners = set()
        for _ in range(15):
            game, points = playGame([RandomStrategy(), RandomStrategy()])
            self.assertEqual(len(points), 2)
            if game.winner:
                self.assertGreaterEqual(game.winner.points, POINTS_TO_WIN)
                winners.add(game.winner.id)
        self.assertEqual(winners, {1, 2})
