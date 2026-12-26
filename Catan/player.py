import random
from collections import Counter

from Catan.board import PLACE_EDGES, RESOURCES

MAX_STREETS = 15
MAX_COLONIES = 5
MAX_CITIES = 4

POINT_CARD = "point" # the other development cards are named after their move

class Player:
    def __init__(self, id, game):
        self.id = id # from 1
        self.game = game
        self.resources = dict.fromkeys(RESOURCES, 0)
        self.streets = []
        self.streetLength = 0 # the longest one
        self.colonies = []
        self.cities = []
        self.harbors = set()
        self.cards = Counter() # the development cards that can be used
        self.newCards = Counter() # the ones bought in this turn: they can be used from the next one
        self.cardUsed = False # only one in a turn
        self.pointCards = 0
        self.boughtCards = 0
        self.usedKnights = 0

    def __repr__(self):
        return f"Player {self.id}"

    @property
    def visiblePoints(self):
        """What the opponents see: everything but the cards worth a point"""
        return len(self.colonies) + 2*len(self.cities) + 2*(self.game.longestStreetOwner is self) + 2*(self.game.largestArmyOwner is self)

    @property
    def points(self):
        return self.visiblePoints + self.pointCards

    def hiddenCards(self):
        """The development cards that the opponents can't see"""
        return self.cards + self.newCards + Counter({POINT_CARD: self.pointCards})

    def resourceCount(self):
        return sum(self.resources.values())

    def randomCard(self):
        return random.choice(list(Counter(self.resources).elements()))

    def canPay(self, cost):
        return all(self.resources[resource] >= amount for resource, amount in cost.items())

    def tradePrice(self, resource):
        if resource in self.harbors:
            return 2
        return 3 if "3:1" in self.harbors else 4

    def possibleTrades(self):
        """The couples (resource to take, resource to give)"""
        return [(take, give) for give in RESOURCES if self.resources[give] >= self.tradePrice(give)
                for take in RESOURCES if take != give and self.game.bank[take] > 0]

    def possibleStreets(self):
        if len(self.streets) == MAX_STREETS:
            return []
        ends = {place for edge in self.streets for place in edge if self.canCross(place)}
        return sorted({edge for place in ends for edge in PLACE_EDGES[place] if self.game.board.streets[edge] is None})

    def possibleColonies(self):
        if len(self.colonies) == MAX_COLONIES:
            return []
        return sorted(place for place in {place for edge in self.streets for place in edge} if self.game.board.isFree(place))

    def possibleCities(self):
        return [place.id for place in self.colonies] if len(self.cities) < MAX_CITIES else []

    def canCross(self, place):
        """A street can reach an opponent's colony or city but not go past it"""
        return self.game.board.buildings.get(place, (self.id, ))[0] == self.id

    def longestStreet(self):
        neighbours = {} # the places connected by the streets of the player
        for a, b in self.streets:
            neighbours.setdefault(a, []).append(b)
            neighbours.setdefault(b, []).append(a)

        def longestFrom(place, used):
            longest = 0
            for end in neighbours[place]:
                edge = frozenset((place, end))
                if edge not in used:
                    longest = max(longest, 1 + (longestFrom(end, used | {edge}) if self.canCross(end) else 0))
            return longest

        return max((longestFrom(place, frozenset()) for place in neighbours), default=0)
