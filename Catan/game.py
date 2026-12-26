"""The rules of the game, in the 1v1 mode of Colonist. The sources are in README.md"""
import random
from collections import Counter, defaultdict, deque
from enum import IntEnum
from itertools import combinations_with_replacement

from Catan.board import PLACE_EDGES, RESOURCES, Board
from Catan.dice import BalancedDice
from Catan.player import Player

POINTS_TO_WIN = 15
MAX_CARDS_ON_SEVEN = 9 # who has more discards half of them
MIN_POINTS_FOR_ROBBER = 3 # visible points: the robber can't hit who has fewer

class Move(IntEnum):
    # The moves of a turn
    PassTurn = 0
    BuyCard = 1
    PlaceStreet = 2
    PlaceColony = 3
    PlaceCity = 4
    TradeBank = 5
    UseKnight = 6
    UseMonopoly = 7
    UseRoadBuilding = 8
    UseYearOfPlenty = 9
    RollDice = 10
    # The moves imposed by the rules, of which only the parameter can be chosen
    InitialColony = 11
    InitialStreet = 12
    FreeStreet = 13
    Discard = 14
    MoveRobber = 15

TURN_MOVES = [move for move in Move if move <= Move.RollDice]

COSTS = {Move.BuyCard: {"iron": 1, "crop": 1, "sheep": 1},
         Move.PlaceStreet: {"wood": 1, "clay": 1},
         Move.PlaceColony: {"wood": 1, "clay": 1, "crop": 1, "sheep": 1},
         Move.PlaceCity: {"iron": 3, "crop": 2}}

# How many development cards there are for each move, besides the ones worth a point
CARDS = {Move.UseKnight: 14, Move.UseMonopoly: 2, Move.UseRoadBuilding: 2, Move.UseYearOfPlenty: 2}
POINT_CARD = "point"
POINT_CARDS = 5

class Game:
    """
    player is who has to choose, choices() what they can do and play() does it.
    The parameters of the moves are simple values: the id of a place or of a tile, an edge, one or two resources.
    """
    def __init__(self, nPlayers=2):
        self.board = Board()
        self.dice = BalancedDice(nPlayers)
        self.bank = dict.fromkeys(RESOURCES, 19)
        self.deck = list(Counter({**CARDS, POINT_CARD: POINT_CARDS}).elements())
        random.shuffle(self.deck)
        self.players = [Player(i + 1, self) for i in range(nPlayers)]
        self.turn = 0
        self.currentPlayer = self.players[0]
        self.lastRoll = None
        self.diceRolled = False # in this turn
        self.longestStreetOwner = None
        self.longestStreetLength = 4 # what has to be exceeded to become the owner
        self.largestArmyOwner = None
        # The moves imposed by the rules, to be made before going on with the turn. At the beginning they are the initial positions
        self.forced = deque((player, move) for player in self.players + self.players[::-1] for move in (Move.InitialColony, Move.InitialStreet))

    @property
    def player(self):
        return self.forced[0][0] if self.forced else self.currentPlayer

    @property
    def winner(self):
        """Nobody can win during the turn of an opponent"""
        return self.currentPlayer if self.currentPlayer.points >= POINTS_TO_WIN else None

    ######################### WHAT CAN BE DONE #########################

    def choices(self):
        """The available moves, each one with its possible parameters"""
        if self.forced:
            moves = [self.forced[0][1]]
        elif self.diceRolled:
            moves = [move for move in TURN_MOVES if move != Move.RollDice]
        else:
            moves = [Move.RollDice, *CARDS]
        options = {move: self.options(self.player, move) for move in moves}
        return {move: parameters for move, parameters in options.items() if parameters}

    def options(self, player, move):
        """The possible parameters of a move: [None] if it doesn't need one, [] if it can't be made"""
        if move in COSTS and not player.canPay(COSTS[move]):
            return []
        if move in CARDS and (player.cardUsed or not player.cards[move]):
            return []
        match move:
            case Move.BuyCard:
                return [None] if self.deck else []
            case Move.PlaceStreet | Move.FreeStreet:
                return player.possibleStreets()
            case Move.UseRoadBuilding:
                return [None] if player.possibleStreets() else []
            case Move.PlaceColony:
                return player.possibleColonies()
            case Move.PlaceCity:
                return player.possibleCities()
            case Move.TradeBank:
                return player.possibleTrades()
            case Move.UseMonopoly:
                return list(RESOURCES)
            case Move.UseYearOfPlenty:
                return [couple for couple in combinations_with_replacement(RESOURCES, 2) if all(self.bank[r] >= couple.count(r) for r in couple)]
            case Move.InitialColony:
                return [place.id for place in self.board.places if self.board.isFree(place.id)]
            case Move.InitialStreet:
                return PLACE_EDGES[player.colonies[-1].id]
            case Move.Discard:
                return [resource for resource in RESOURCES if player.resources[resource] > 0]
            case Move.MoveRobber:
                return self.robberTiles(player)
            case _:
                return [None]

    def robberTiles(self, player):
        tiles = [tile for tile in self.board.tiles if tile is not self.board.robber]
        allowed = [tile for tile in tiles if not any(self.isProtected(place.owner, player) for place in tile.places)]
        return [tile.id for tile in allowed or tiles] # with 2 players some are always allowed

    def isProtected(self, owner, player):
        return owner not in (None, player) and owner.visiblePoints < MIN_POINTS_FOR_ROBBER

    ######################### DOING IT #########################

    def play(self, move, parameter=None):
        player = self.player
        if self.forced:
            self.forced.popleft()
        if move in COSTS:
            self.pay(player, COSTS[move])
        if move in CARDS:
            player.cards[move] -= 1
            player.cardUsed = True
        match move:
            case Move.PassTurn:
                self.passTurn()
            case Move.RollDice:
                self.rollDice()
            case Move.BuyCard:
                self.drawCard(player)
            case Move.PlaceStreet | Move.FreeStreet | Move.InitialStreet:
                self.placeStreet(player, parameter)
            case Move.PlaceColony | Move.InitialColony:
                self.placeColony(player, self.board.places[parameter])
                if move == Move.InitialColony and len(player.colonies) == 2: # the second one gives the first resources
                    for tile in self.board.places[parameter].tiles:
                        if tile.resource != "desert":
                            self.give(player, tile.resource)
            case Move.PlaceCity:
                self.placeCity(player, self.board.places[parameter])
            case Move.TradeBank:
                take, give = parameter
                self.pay(player, {give: player.tradePrice(give)})
                self.give(player, take)
            case Move.UseKnight:
                player.usedKnights += 1
                self.updateLargestArmy(player)
                self.forced.append((player, Move.MoveRobber))
            case Move.UseMonopoly:
                for opponent in self.players:
                    if opponent is not player:
                        self.transfer(opponent, player, parameter, opponent.resources[parameter])
            case Move.UseRoadBuilding:
                self.forced.extend([(player, Move.FreeStreet)] * 2)
            case Move.UseYearOfPlenty:
                for resource in parameter:
                    self.give(player, resource)
            case Move.Discard:
                self.pay(player, {parameter: 1})
            case Move.MoveRobber:
                self.moveRobber(player, self.board.tiles[parameter])
        # The second street of a road building card is lost if there is no room for it
        while self.forced and not self.options(*self.forced[0]):
            self.forced.popleft()

    def passTurn(self):
        self.currentPlayer.cards.update(self.currentPlayer.newCards)
        self.currentPlayer.newCards.clear()
        self.currentPlayer.cardUsed = False
        self.turn += 1
        self.currentPlayer = self.players[self.turn % len(self.players)]
        self.diceRolled = False

    def rollDice(self):
        self.diceRolled = True
        self.lastRoll = self.dice.roll(self.currentPlayer.id)
        if self.lastRoll != 7:
            self.produce(self.lastRoll)
            return
        for player in self.players:
            if player.resourceCount() > MAX_CARDS_ON_SEVEN:
                self.forced.extend([(player, Move.Discard)] * (player.resourceCount() // 2))
        self.forced.append((self.currentPlayer, Move.MoveRobber))

    def produce(self, number):
        owed = defaultdict(Counter) # for each resource, how many cards each player should receive
        for tile in self.board.tiles:
            if tile.number == number and tile is not self.board.robber:
                for place in tile.places:
                    if place.owner is not None:
                        owed[tile.resource][place.owner] += place.level
        for resource, amounts in owed.items():
            # If the cards are not enough for everybody nobody receives them, unless they are all for the same player
            if amounts.total() <= self.bank[resource] or len(amounts) == 1:
                for player, amount in amounts.items():
                    self.give(player, resource, amount)

    def give(self, player, resource, amount=1):
        amount = min(amount, self.bank[resource])
        self.bank[resource] -= amount
        player.resources[resource] += amount

    def pay(self, player, cost):
        assert player.canPay(cost), f"{player} can't pay {cost}"
        for resource, amount in cost.items():
            player.resources[resource] -= amount
            self.bank[resource] += amount

    def transfer(self, giver, receiver, resource, amount=1):
        giver.resources[resource] -= amount
        receiver.resources[resource] += amount

    def drawCard(self, player):
        card = self.deck.pop()
        player.boughtCards += 1
        if card == POINT_CARD:
            player.pointCards += 1
        else:
            player.newCards[card] += 1

    def moveRobber(self, player, tile):
        self.board.robber = tile
        owners = dict.fromkeys(place.owner for place in tile.places if place.owner not in (None, player))
        victims = [owner for owner in owners if owner.resourceCount() > 0 and not self.isProtected(owner, player)]
        if victims:
            victim = random.choice(victims)
            self.transfer(victim, player, victim.randomCard())

    def placeStreet(self, player, edge):
        self.board.streets[edge] = player
        player.streets.append(edge)
        self.updateLongestStreet()

    def placeColony(self, player, place):
        place.owner = player
        place.level = 1
        player.colonies.append(place)
        if place.harbor:
            player.harbors.add(place.harbor)
        self.updateLongestStreet() # it can interrupt the street of an opponent

    def placeCity(self, player, place):
        place.level = 2
        player.colonies.remove(place)
        player.cities.append(place)

    def updateLongestStreet(self):
        """In case of a tie it stays with its owner. If the owner lost it and the tie is among the others, nobody has it"""
        lengths = {player: player.longestStreet() for player in self.players}
        longest = max(lengths.values())
        candidates = [player for player, length in lengths.items() if length == longest]
        owner = None
        if longest >= 5:
            if self.longestStreetOwner in candidates:
                owner = self.longestStreetOwner
            elif len(candidates) == 1:
                owner = candidates[0]
        self.longestStreetOwner = owner
        self.longestStreetLength = longest if owner else 4

    def updateLargestArmy(self, player):
        toExceed = self.largestArmyOwner.usedKnights if self.largestArmyOwner else 2
        if player.usedKnights > toExceed:
            self.largestArmyOwner = player
