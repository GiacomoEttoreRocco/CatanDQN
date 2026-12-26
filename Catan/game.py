"""The rules of the game, in the 1v1 mode of Colonist. The sources are in README.md"""
import random
from collections import Counter, defaultdict
from enum import IntEnum
from itertools import combinations_with_replacement

from Catan.board import PLACE_EDGES, RESOURCES, Board
from Catan.dice import BalancedDice
from Catan.player import POINT_CARD, Player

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
POINT_CARDS = 5

def twin(thing, **changes):
    """A copy of an object that shares with it everything but the changes"""
    other = object.__new__(type(thing))
    other.__dict__.update(thing.__dict__, **changes)
    return other

class Game:
    """
    player is who has to choose, choices() what they can do and play() does it.
    The parameters of the moves are simple values: the id of a place or of a tile, an edge, one or two resources.

    The lists and the dictionaries are never modified: new ones take their place. So the copies of a game can share them.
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
        self.forced = tuple((player, move) for player in self.players + self.players[::-1] for move in (Move.InitialColony, Move.InitialStreet))

    def copy(self):
        """A game that goes on from here on its own"""
        other = twin(self, board=twin(self.board), dice=twin(self.dice))
        twins = {player: twin(player, game=other) for player in self.players}
        other.players = list(twins.values())
        other.currentPlayer = twins[self.currentPlayer]
        other.longestStreetOwner, other.largestArmyOwner = twins.get(self.longestStreetOwner), twins.get(self.largestArmyOwner)
        other.forced = tuple((twins[player], move) for player, move in self.forced)
        return other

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
        allowed = [tile for tile in tiles if not any(map(self.isProtected, self.opponentsOn(player, tile)))]
        return [tile.id for tile in allowed or tiles] # with 2 players some are always allowed

    def isProtected(self, opponent):
        return opponent.visiblePoints < MIN_POINTS_FOR_ROBBER

    def opponentsOn(self, player, tile):
        """Who has a colony or a city next to a tile"""
        owners = {self.board.buildings[place.id][0] for place in tile.places if place.id in self.board.buildings}
        return [opponent for opponent in self.players if opponent.id in owners and opponent is not player]

    def victims(self, player, tile):
        """Who can be stolen a card from, with the robber on a tile"""
        return [opponent for opponent in self.opponentsOn(player, tile) if opponent.resourceCount() > 0 and not self.isProtected(opponent)]

    def outcomes(self, move, parameter=None):
        """What can come out of a move and how likely it is, for what the player can know. It is only None if there is nothing random"""
        player, odds = self.player, {None: 1}
        if move == Move.RollDice:
            odds = self.dice.weights(player.id)
        elif move == Move.BuyCard: # for the player the cards of the opponents could still be in the deck
            odds = sum((opponent.hiddenCards() for opponent in self.players if opponent is not player), Counter(self.deck))
        elif move == Move.MoveRobber:
            victims = self.victims(player, self.board.tiles[parameter])
            if victims:
                odds = {(victim.id, resource): amount / victim.resourceCount() for victim in victims for resource, amount in victim.resources.items()}
        total = sum(odds.values())
        return {outcome: chance / total for outcome, chance in odds.items() if chance}

    ######################### DOING IT #########################

    def play(self, move, parameter=None, outcome=None):
        """One of the outcomes of the move can be imposed, to see what would happen"""
        player = self.player
        self.forced = self.forced[1:]
        if move in COSTS:
            self.pay(player, COSTS[move])
        if move in CARDS:
            player.cards = player.cards - Counter([move])
            player.cardUsed = True
        match move:
            case Move.PassTurn:
                self.passTurn()
            case Move.RollDice:
                self.rollDice(outcome)
            case Move.BuyCard:
                self.drawCard(player, outcome)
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
                self.impose(player, Move.MoveRobber)
            case Move.UseMonopoly:
                for opponent in self.players:
                    if opponent is not player:
                        self.transfer(opponent, player, parameter, opponent.resources[parameter])
            case Move.UseRoadBuilding:
                self.impose(player, Move.FreeStreet, 2)
            case Move.UseYearOfPlenty:
                for resource in parameter:
                    self.give(player, resource)
            case Move.Discard:
                self.pay(player, {parameter: 1})
            case Move.MoveRobber:
                self.moveRobber(player, self.board.tiles[parameter], outcome)
        # The second street of a road building card is lost if there is no room for it
        while self.forced and not self.options(*self.forced[0]):
            self.forced = self.forced[1:]

    def impose(self, player, move, times=1):
        self.forced += ((player, move), ) * times

    def passTurn(self):
        self.currentPlayer.cards = self.currentPlayer.cards + self.currentPlayer.newCards
        self.currentPlayer.newCards = Counter()
        self.currentPlayer.cardUsed = False
        self.turn += 1
        self.currentPlayer = self.players[self.turn % len(self.players)]
        self.diceRolled = False

    def rollDice(self, total=None):
        self.diceRolled = True
        self.lastRoll = self.dice.roll(self.currentPlayer.id, total)
        if self.lastRoll != 7:
            self.produce(self.lastRoll)
            return
        for player in self.players:
            if player.resourceCount() > MAX_CARDS_ON_SEVEN:
                self.impose(player, Move.Discard, player.resourceCount() // 2)
        self.impose(self.currentPlayer, Move.MoveRobber)

    def produce(self, number):
        owed = defaultdict(Counter) # for each resource, how many cards each player should receive
        for tile in self.board.tiles:
            if tile.number == number and tile is not self.board.robber:
                for place in tile.places:
                    if place.id in self.board.buildings:
                        owner, level = self.board.buildings[place.id]
                        owed[tile.resource][owner] += level
        for resource, amounts in owed.items():
            # If the cards are not enough for everybody nobody receives them, unless they are all for the same player
            if amounts.total() <= self.bank[resource] or len(amounts) == 1:
                for owner, amount in amounts.items():
                    self.give(self.players[owner - 1], resource, amount)

    def give(self, player, resource, amount=1):
        amount = min(amount, self.bank[resource])
        self.bank = {**self.bank, resource: self.bank[resource] - amount}
        player.resources = {**player.resources, resource: player.resources[resource] + amount}

    def pay(self, player, cost):
        assert player.canPay(cost), f"{player} can't pay {cost}"
        player.resources = {resource: amount - cost.get(resource, 0) for resource, amount in player.resources.items()}
        self.bank = {resource: amount + cost.get(resource, 0) for resource, amount in self.bank.items()}

    def transfer(self, giver, receiver, resource, amount=1):
        giver.resources = {**giver.resources, resource: giver.resources[resource] - amount}
        receiver.resources = {**receiver.resources, resource: receiver.resources[resource] + amount}

    def drawCard(self, player, card=None):
        card = card or self.deck[-1]
        self.deck = self.deck[:-1]
        player.boughtCards += 1
        if card == POINT_CARD:
            player.pointCards += 1
        else:
            player.newCards = player.newCards + Counter([card])

    def moveRobber(self, player, tile, stolen=None):
        """stolen is the id of the victim and the resource"""
        self.board.robber = tile
        victims = self.victims(player, tile)
        if victims and not stolen:
            victim = random.choice(victims)
            stolen = victim.id, victim.randomCard()
        if stolen:
            victim, resource = stolen
            self.transfer(self.players[victim - 1], player, resource)

    def placeStreet(self, player, edge):
        self.board.streets = {**self.board.streets, edge: player.id}
        player.streets = [*player.streets, edge]
        self.updateLongestStreet([player])

    def placeColony(self, player, place):
        self.board.buildings = {**self.board.buildings, place.id: (player.id, 1)}
        player.colonies = [*player.colonies, place]
        if place.harbor:
            player.harbors = player.harbors | {place.harbor}
        self.updateLongestStreet([opponent for opponent in self.players if opponent is not player]) # it can interrupt their streets

    def placeCity(self, player, place):
        self.board.buildings = {**self.board.buildings, place.id: (player.id, 2)}
        player.colonies = [colony for colony in player.colonies if colony is not place]
        player.cities = [*player.cities, place]

    def updateLongestStreet(self, changed):
        """
        changed are the players whose streets can be longer or shorter than before.
        In case of a tie it stays with its owner. If the owner lost it and the tie is among the others, nobody has it.
        """
        for player in changed:
            player.streetLength = player.longestStreet()
        longest = max(player.streetLength for player in self.players)
        candidates = [player for player in self.players if player.streetLength == longest]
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
