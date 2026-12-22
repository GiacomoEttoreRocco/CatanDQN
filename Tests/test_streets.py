import unittest

from helpers import board, give, newGame, placeColony, placeStreets
from Command import commands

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
        self.assertEqual(self.game.longestStreetOwner.id, owner)
        for player in self.game.players:
            self.assertEqual(player._victoryPoints - player.nColonies, 2 if player.id == owner else 0)

    def testLine(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42), (42, 43))
        self.check(4, 0)
        placeStreets(self.player1, (43, 44))
        self.check(5, 1)

    def testBranch(self):
        placeStreets(self.player1, (41, 49), (39, 40), (40, 41), (41, 42), (42, 43), (43, 44))
        self.check(5, 1)

    def testTwoRingsWithACommonSide(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 49), (41, 42), (42, 43), (43, 51), (50, 51), (49, 50), (48, 49), (47, 48), (39, 47))
        self.check(11, 1)

    def testRingWithoutOneSide(self):
        for missing in ((41, 42), (41, 49)):
            self.setUp()
            placeStreets(self.player2, missing)
            edges = [(39, 40), (40, 41), (41, 49), (41, 42), (42, 43), (43, 51), (50, 51), (49, 50), (48, 49), (47, 48), (39, 47)]
            placeStreets(self.player1, *[e for e in edges if e != missing])
            self.check(10, 1)

    def testClosedRing(self):
        placeStreets(self.player1, *RING)
        self.check(6, 1)

    def testRingWithTail(self):
        placeStreets(self.player1, *RING, (30, 40))
        self.check(7, 1)

    def testDisconnectedGroups(self):
        placeStreets(self.player1, *RING, *SECOND_RING, *TAIL)
        self.check(10, 1)
        self.setUp()
        placeStreets(self.player1, *BROKEN_LINE)
        self.check(5, 1)

    def testOwnColonyDoesNotInterrupt(self):
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42))
        placeColony(self.player1, 42)
        placeStreets(self.player1, (42, 43), (43, 44))
        self.check(5, 1)

    def testOpponentColonyInterrupts(self):
        placeStreets(self.player1, (28, 38), (38, 39), (39, 40), (40, 41), (41, 42))
        placeColony(self.player2, 42)
        placeStreets(self.player1, (42, 43), (43, 44))
        self.check(5, 1)

    def testTheOwnerKeepsItInCaseOfTie(self):
        placeStreets(self.player2, (29, 30), (30, 31), (31, 32), (32, 33), (33, 34))
        placeStreets(self.player1, (39, 40), (40, 41), (41, 42), (42, 43), (43, 44))
        self.check(5, 2)

    def testANewColonyTakesItAway(self):
        placeStreets(self.player1, (0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6))
        self.check(6, 1)
        give(self.player2, wood=1, clay=1, crop=1, sheep=1)
        colony = commands.PlaceColonyCommand(self.player2, board().places[3])
        colony.execute()
        self.check(4, 0)
        colony.undo()
        self.check(6, 1)
        colony.redo()
        self.check(4, 0)

    def testItGoesToThePlayerWithTheNextOne(self):
        placeStreets(self.player2, *BROKEN_LINE)
        self.check(5, 2)
        placeStreets(self.player1, *RING, *SECOND_RING, *TAIL)
        self.check(10, 1)
        for place in (21, 33, 23, 40, 48):
            placeColony(self.player2, place)
        placeStreets(self.player2, (3, 4))
        self.check(5, 2)

if __name__ == '__main__':
    unittest.main()
