import unittest

from Catan.game import Move
from helpers import give, newGame, placeColonies, placeStreets, roll

RING = [(39, 40), (40, 41), (41, 49), (48, 49), (47, 48), (39, 47)]
SECOND_RING = [(22, 23), (23, 24), (24, 35), (34, 35), (33, 34), (22, 33)]
TAIL = [(19, 20), (20, 21), (11, 21), (9, 19), (21, 22)]
BROKEN_LINE = [(4, 5), (5, 6), (6, 14), (15, 25), (25, 26), (26, 37), (36, 37), (36, 46)] # (14, 15) is missing

class TestLongestStreet(unittest.TestCase):
    def setUp(self):
        self.game = newGame()
        self.player1, self.player2 = self.game.players

    def check(self, length, owner):
        self.assertEqual(self.game.longestStreetLength, length)
        self.assertIs(self.game.longestStreetOwner, owner)
        for player in self.game.players:
            self.assertEqual(player.points - len(player.colonies), 2 if player is owner else 0)

    def testLine(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42), (42, 43))
        self.check(4, None)
        placeStreets(self.player1, (43, 44))
        self.check(5, self.player1)

    def testBranch(self):
        placeStreets(self.player1, (41, 49), (39, 40), (40, 41), (41, 42), (42, 43), (43, 44))
        self.check(5, self.player1)

    def testTwoRingsWithACommonSide(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 49), (41, 42), (42, 43), (43, 51), (50, 51), (49, 50), (48, 49), (47, 48), (39, 47))
        self.check(11, self.player1)

    def testRingWithoutOneSide(self):
        for missing in ((41, 42), (41, 49)):
            self.setUp()
            placeStreets(self.player2, missing)
            edges = [(39, 40), (40, 41), (41, 49), (41, 42), (42, 43), (43, 51), (50, 51), (49, 50), (48, 49), (47, 48), (39, 47)]
            placeStreets(self.player1, *[edge for edge in edges if edge != missing])
            self.check(10, self.player1)

    def testClosedRing(self):
        placeStreets(self.player1, *RING)
        self.check(6, self.player1)

    def testRingWithTail(self):
        placeStreets(self.player1, *RING, (30, 40))
        self.check(7, self.player1)

    def testDisconnectedGroups(self):
        placeStreets(self.player1, *RING, *SECOND_RING, *TAIL)
        self.check(10, self.player1)
        self.setUp()
        placeStreets(self.player1, *BROKEN_LINE)
        self.check(5, self.player1)

    def testOwnColonyDoesNotInterrupt(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42))
        placeColonies(self.player1, 42)
        placeStreets(self.player1, (42, 43), (43, 44))
        self.check(5, self.player1)

    def testOpponentColonyInterrupts(self):
        placeStreets(self.player1, (28, 38), (38, 39), (39, 40), (40, 41), (41, 42))
        placeColonies(self.player2, 42)
        placeStreets(self.player1, (42, 43), (43, 44))
        self.check(5, self.player1)

    def testTheOwnerKeepsItInCaseOfTie(self):
        placeStreets(self.player2, (29, 30), (30, 31), (31, 32), (32, 33), (33, 34))
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42), (42, 43), (43, 44))
        self.check(5, self.player2)

    def testANewColonyTakesItAway(self):
        placeStreets(self.player1, (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6))
        self.check(6, self.player1)
        self.game.play(Move.PassTurn)
        roll(self.game, 2)
        placeStreets(self.player2, (2, 10))
        give(self.player2, wood=1, clay=1, crop=1, sheep=1)
        self.game.play(Move.PlaceColony, 2)
        self.check(4, None)

    def testItGoesToThePlayerWithTheNextOne(self):
        placeStreets(self.player2, *BROKEN_LINE)
        self.check(5, self.player2)
        placeStreets(self.player1, *RING, *SECOND_RING, *TAIL)
        self.check(10, self.player1)
        placeColonies(self.player2, 21, 33, 23, 40, 48)
        self.check(5, self.player2)

    def testNobodyHasItInCaseOfTieAmongTheOthers(self):
        self.game = newGame(3)
        first, second, third = self.game.players
        placeStreets(first, (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6))
        placeStreets(second, (16, 17), (17, 18), (18, 19), (19, 20), (20, 21))
        placeStreets(third, (39, 40), (40, 41), (41, 42), (42, 43), (43, 44))
        self.check(6, first)
        placeColonies(second, 3)
        self.check(4, None)

class TestPossibleStreets(unittest.TestCase):
    def setUp(self):
        self.game = newGame()
        self.player, self.opponent = self.game.players

    def testAroundTheOwnOnes(self):
        placeStreets(self.player, (0, 1))
        self.assertEqual(self.player.possibleStreets(), [(0, 8), (1, 2)])
        placeStreets(self.opponent, (1, 2))
        self.assertEqual(self.player.possibleStreets(), [(0, 8)])

    def testNotPastAnOpponent(self):
        placeStreets(self.player, (0, 1))
        placeColonies(self.opponent, 1)
        self.assertEqual(self.player.possibleStreets(), [(0, 8)])

    def testAtMostFifteen(self):
        placeStreets(self.player, *RING, *SECOND_RING, (19, 20))
        self.assertTrue(self.player.possibleStreets())
        placeStreets(self.player, (20, 21), (21, 22))
        self.assertEqual(self.player.possibleStreets(), [])
