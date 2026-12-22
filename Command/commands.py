from dataclasses import dataclass
from Command.action import Action, CompositeAction
import Classes.Player as Player
import Classes.Game as Game
import Classes.Board as Board
import Classes.CatanGraph as cg
import Classes.Bank as Bank
import random
import numpy as np

# For each card, where the player keeps the usable ones and the ones bought in this turn
DEV_CARDS = {"knight": ("unusedKnights", "justBoughtKnights"),
             "monopoly": ("monopolyCard", "justBoughtMonopolyCard"),
             "road_building": ("roadBuildingCard", "justBoughtRoadBuildingCard"),
             "year_of_plenty": ("yearOfPlentyCard", "justBoughtYearOfPlentyCard")}

def add(player, attribute, amount):
    setattr(player, attribute, getattr(player, attribute) + amount)

######################### RESOURCES #########################

class ResourceAction(Action):
    amount = 1

    def execute(self):
        self.hand()[self.resource] += self.amount

    def undo(self):
        self.hand()[self.resource] -= self.amount

    def __repr__(self) -> str:
        return f'{self.__class__.__name__} res: {self.resource}'

@dataclass(repr=False)
class AddResourceToPlayer(ResourceAction):
    player: Player
    resource: str

    def hand(self):
        return self.player.resources

class RemoveResourceToPlayer(AddResourceToPlayer):
    amount = -1

    def execute(self):
        assert self.player.resources[self.resource] > 0, f"Player {self.player.id} does not have {self.resource}"
        super().execute()

@dataclass(repr=False)
class AddResourceToBank(ResourceAction):
    resource: str

    def hand(self):
        return Bank.Bank().resources

class RemoveResourceToBank(AddResourceToBank):
    amount = -1

@dataclass(repr=False)
class BankGiveResourceCommand(CompositeAction):
    player: Player
    resource: str

    def execute(self):
        if self.resource != "desert" and Bank.Bank().resources[self.resource] > 0:
            self.run(AddResourceToPlayer(self.player, self.resource), RemoveResourceToBank(self.resource))

@dataclass(repr=False)
class PlayerSpendResourceCommand(CompositeAction):
    player: Player
    resource: str

    def execute(self):
        self.run(RemoveResourceToPlayer(self.player, self.resource), AddResourceToBank(self.resource))

def payment(player, *resources):
    return [PlayerSpendResourceCommand(player, resource) for resource in resources]

@dataclass(repr=False)
class DiscardResourceCommand(CompositeAction):
    player: Player
    resource: str

    def execute(self):
        self.run(PlayerSpendResourceCommand(self.player, self.resource))

@dataclass(repr=False)
class TradeBankCommand(CompositeAction):
    player: Player
    coupleOfResources: tuple

    def execute(self):
        toTake, toGive = self.coupleOfResources
        price = Bank.Bank().resourceToAsk(self.player, toGive)
        self.run(BankGiveResourceCommand(self.player, toTake), *payment(self.player, *[toGive]*price))

######################### TURN #########################

@dataclass(repr=False)
class DefaultPassTurnCommand(Action):
    player: Player

    def execute(self):
        self.changeTurn(1)

    def undo(self):
        self.changeTurn(-1)

    def changeTurn(self, amount):
        game = self.player.game
        game.actualTurn += amount
        game.currentTurnPlayer = game.players[game.actualTurn%game.nplayers]

@dataclass(repr=False)
class InitialTurnSetupCommand(Action):
    """The turn is over: the cards just bought become usable"""
    player: Player

    def execute(self):
        names = ["turnCardUsed", *(name for pair in DEV_CARDS.values() for name in pair)]
        self.previous = {name: getattr(self.player, name) for name in names}
        for usable, justBought in DEV_CARDS.values():
            add(self.player, usable, getattr(self.player, justBought))
            setattr(self.player, justBought, 0)
        self.player.turnCardUsed = False

    def undo(self):
        for name, value in self.previous.items():
            setattr(self.player, name, value)

@dataclass(repr=False)
class DiceProductionCommand(CompositeAction):
    game: Game

    def __post_init__(self):
        self.dice = self.game.dices[self.game.actualTurn]

    def execute(self):
        if(self.dice == 7):
            self.run(SevenOnDicesCommand(self.game.currentTurnPlayer))
            return
        for tile in Board.Board().tiles:
            if tile.number == self.dice and tile.identificator != Board.Board().robberTile:
                for place in [Board.Board().places[p] for p in tile.associatedPlaces]:
                    if(place.owner != 0):
                        for _ in range(2 if place.isCity else 1):
                            self.run(BankGiveResourceCommand(self.game.players[place.owner-1], tile.resource))

@dataclass(repr=False)
class PassTurnCommand(CompositeAction):
    player: Player
    thingNeeded: None = None # not used: all the moves of a turn receive two parameters

    def execute(self):
        self.run(DefaultPassTurnCommand(self.player), InitialTurnSetupCommand(self.player), DiceProductionCommand(self.player.game))

    __repr__ = Action.__repr__ # its actions would fill the list on the screen

######################### ROBBER #########################

@dataclass(repr=False)
class SetRobberTile(Action):
    tilePosition: cg.Tile

    def execute(self):
        self.previousPosition = Board.Board().robberTile
        Board.Board().robberTile = self.tilePosition

    def undo(self):
        Board.Board().robberTile = self.previousPosition

    def __repr__(self) -> str:
        return f'{self.__class__.__name__} tile: {self.tilePosition}'

@dataclass(repr=False)
class StealResourceCommand(CompositeAction):
    player: Player
    tile: cg.Tile

    def execute(self):
        victims = []
        for place in self.tile.associatedPlaces:
            ownerId = Board.Board().places[place].owner
            if ownerId == 0: # empty place: nobody to steal from
                continue
            owner = self.player.game.players[ownerId-1]
            if owner not in victims and owner != self.player and owner.resourceCount() > 0:
                victims.append(owner)
        if(len(victims) > 0):
            victim = random.choice(victims)
            resource = victim.stealFromMe()
            self.run(AddResourceToPlayer(self.player, resource), RemoveResourceToPlayer(victim, resource))

@dataclass(repr=False)
class UseRobberCommand(CompositeAction):
    player: Player
    tilePosition: cg.Tile

    def execute(self):
        self.run(SetRobberTile(self.tilePosition), StealResourceCommand(self.player, Board.Board().tiles[self.tilePosition]))

@dataclass(repr=False)
class SevenOnDicesCommand(CompositeAction):
    player: Player

    def execute(self):
        for player in self.player.game.players:
            if(player.resourceCount() >= 7):
                for _ in range(player.resourceCount()//2):
                    _, resource = player.strategy.chooseParameters(DiscardResourceCommand, player)
                    self.run(DiscardResourceCommand(player, resource))
        _, position = self.player.strategy.chooseParameters(UseRobberCommand, self.player)
        self.run(UseRobberCommand(self.player, position))

######################### STREETS, COLONIES AND CITIES #########################

@dataclass(repr=False)
class PlaceFreeStreetCommand(Action):
    player: Player
    edge: tuple

    def execute(self):
        Board.Board().edges[self.edge] = self.player.id
        self.player.nStreets += 1
        self.player.ownedStreets.append(self.edge)

    def undo(self):
        Board.Board().edges[self.edge] = 0
        self.player.nStreets -= 1
        self.player.ownedStreets.pop()

@dataclass(repr=False)
class CheckLongestStreetCommand(Action):
    game: Game

    def execute(self):
        self.previous = (self.game.longestStreetOwner, self.game.longestStreetLength)
        self.assign(*self.game.longestStreetPlayer())

    def undo(self):
        self.assign(*self.previous)

    def assign(self, owner, length):
        if(owner != self.game.longestStreetOwner):
            self.game.longestStreetOwner.victoryPointsModification(-2)
            owner.victoryPointsModification(2)
        self.game.longestStreetOwner = owner
        self.game.longestStreetLength = length

@dataclass(repr=False)
class PlaceInitialStreetCommand(CompositeAction):
    player: Player
    edge: tuple

    def execute(self):
        self.run(PlaceFreeStreetCommand(self.player, self.edge), DefaultPassTurnCommand(self.player))

    __repr__ = Action.__repr__

@dataclass(repr=False)
class PlaceStreetCommand(CompositeAction):
    player: Player
    edge: tuple

    def execute(self):
        self.run(*payment(self.player, "wood", "clay"), PlaceFreeStreetCommand(self.player, self.edge), CheckLongestStreetCommand(self.player.game))

@dataclass(repr=False)
class PlaceInitialColonyCommand(Action): # coincide con il default
    player: Player
    place: cg.Place

    def execute(self):
        self.place.owner = self.player.id
        self.place.isColony = True
        self.player.victoryPointsModification(1)
        self.player.nColonies += 1
        self.player.ownedColonies.append(self.place.id)
        if(self.place.harbor != ""):
            self.player.ownedHarbors.append(self.place.harbor)

    def undo(self):
        self.place.owner = 0
        self.place.isColony = False
        self.player.victoryPointsModification(-1)
        self.player.nColonies -= 1
        self.player.ownedColonies.remove(self.place.id)
        if(self.place.harbor != ""):
            self.player.ownedHarbors.pop()

@dataclass(repr=False)
class PlaceSecondColonyCommand(CompositeAction):
    player: Player
    place: cg.Place

    def execute(self):
        self.run(PlaceInitialColonyCommand(self.player, self.place))
        self.run(*[BankGiveResourceCommand(self.player, resource) for resource in self.place.touchedResourses])

@dataclass(repr=False)
class PlaceColonyCommand(CompositeAction):
    player: Player
    place: cg.Place

    def execute(self):
        self.run(*payment(self.player, "wood", "clay", "crop", "sheep"), PlaceInitialColonyCommand(self.player, self.place),
                 CheckLongestStreetCommand(self.player.game))

@dataclass(repr=False)
class PlaceDefaultCityCommand(Action):
    player: Player
    place: cg.Place

    def execute(self):
        self.change(1)
        self.player.ownedColonies.remove(self.place.id)
        self.player.ownedCities.append(self.place.id)

    def undo(self):
        self.change(-1)
        self.player.ownedColonies.append(self.place.id)
        self.player.ownedCities.pop()

    def change(self, amount):
        self.place.isCity = amount == 1
        self.place.isColony = amount == -1
        self.player.victoryPointsModification(amount)
        self.player.nCities += amount
        self.player.nColonies -= amount

@dataclass(repr=False)
class PlaceCityCommand(CompositeAction):
    player: Player
    place: cg.Place

    def execute(self):
        self.run(*payment(self.player, "iron", "iron", "iron", "crop", "crop"), PlaceDefaultCityCommand(self.player, self.place))

######################### DEVELOPMENT CARDS #########################

@dataclass(repr=False)
class TakeDevCard(Action):
    player: Player

    def execute(self):
        self.card = Board.Board().deck[0]
        Board.Board().deck = Board.Board().deck[1:]
        self.change(1)

    def undo(self):
        Board.Board().deck = np.insert(Board.Board().deck, 0, self.card)
        self.change(-1)

    def change(self, amount):
        self.player.boughtCards += amount
        if(self.card == "victory_point"):
            self.player.victoryPointsModification(amount)
            self.player.victoryPointsCards += amount
        else:
            add(self.player, DEV_CARDS[self.card][1], amount)

@dataclass(repr=False)
class BuyDevCardCommand(CompositeAction):
    player: Player
    thingNeeded: None = None # not used, as in PassTurnCommand

    def execute(self):
        self.run(*payment(self.player, "iron", "crop", "sheep"), TakeDevCard(self.player))

@dataclass(repr=False)
class SpendDevCard(Action):
    """Only one card can be used in a turn"""
    player: Player
    card: str

    def execute(self):
        self.player.turnCardUsed = True
        self.change(1)

    def undo(self):
        self.player.turnCardUsed = False
        self.change(-1)

    def change(self, amount):
        add(self.player, DEV_CARDS[self.card][0], -amount)
        if(self.card == "knight"):
            self.player.usedKnights += amount

@dataclass(repr=False)
class CheckLargestArmyCommand(Action):
    game: Game

    def execute(self):
        self.previousOwner = self.game.largestArmyPlayer
        self.assign(self.game.largestArmy())

    def undo(self):
        self.assign(self.previousOwner)

    def assign(self, owner):
        self.game.largestArmyPlayer.victoryPointsModification(-2)
        owner.victoryPointsModification(2)
        self.game.largestArmyPlayer = owner

@dataclass(repr=False)
class UseKnightCommand(CompositeAction):
    player: Player
    tilePosition: cg.Tile

    def execute(self):
        self.run(SpendDevCard(self.player, "knight"), UseRobberCommand(self.player, self.tilePosition), CheckLargestArmyCommand(self.player.game))

@dataclass(repr=False)
class UseMonopolyCardCommand(CompositeAction):
    player: Player
    resource: str

    def execute(self):
        self.run(SpendDevCard(self.player, "monopoly"))
        for p in self.player.game.players:
            if p != self.player:
                for _ in range(p.resources[self.resource]):
                    self.run(RemoveResourceToPlayer(p, self.resource), AddResourceToPlayer(self.player, self.resource))

@dataclass(repr=False)
class UseRoadBuildingCardCommand(CompositeAction):
    player: Player
    edge: tuple

    def execute(self):
        self.run(SpendDevCard(self.player, "road_building"), PlaceFreeStreetCommand(self.player, self.edge))
        # The second street is chosen after placing the first one, which changes the possible positions
        if self.player.nStreets < 15 and len(self.player.calculatePossibleStreets()) > 0:
            _, secondEdge, _ = self.player.strategy.chooseParameters(PlaceFreeStreetCommand, self.player)
            self.run(PlaceFreeStreetCommand(self.player, secondEdge))
        self.run(CheckLongestStreetCommand(self.player.game))

@dataclass(repr=False)
class UseYearOfPlentyCardCommand(CompositeAction):
    player: Player
    resources: tuple

    def execute(self):
        self.run(SpendDevCard(self.player, "year_of_plenty"), *[BankGiveResourceCommand(self.player, resource) for resource in self.resources])
