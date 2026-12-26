"""What the network of TD(λ) knows of a position: a summary of the game from the point of view of one of the two players"""
from functools import lru_cache

from Catan.board import EDGES, NEIGHBOURS, PLACE_EDGES, RESOURCES
from Catan.game import CARDS, COSTS, Move

PENDING_MOVES = (Move.InitialColony, Move.FreeStreet, Move.Discard, Move.MoveRobber)
MAX_DISTANCE = 2 # a place that needs more streets than these to be reached doesn't count
POSITION_FEATURES = 85

# For each place, the position in EDGES of each of its edges and the place at the other end
PLACE_LINKS = [[(EDGES.index(edge), sum(edge) - place) for edge in edges] for place, edges in enumerate(PLACE_EDGES)]

def encodePosition(player):
    """The numbers are divided so that most of them are between 0 and 1"""
    game, board = player.game, player.game.board
    opponent, = (other for other in game.players if other is not player)
    buildings = frozenset(board.buildings.items())
    incomes = income(board.places, board.robber, buildings)
    reachable = reachablePlaces(board.places, buildings, tuple(board.streets.values()))
    features = [game.currentPlayer is player, game.diceRolled, player.cardUsed, len(game.deck) / 25,
                *(cards.get(card, 0) for cards in (player.cards, player.newCards) for card in CARDS),
                (sum(opponent.cards.values()) + sum(opponent.newCards.values()) + opponent.pointCards) / 5]
    for person, points in ((player, player.points), (opponent, opponent.visiblePoints)):
        features += [points / 15, len(person.streets) / 15, len(person.colonies) / 5, len(person.cities) / 4,
                     person.streetLength / 10, game.longestStreetOwner is person, person.usedKnights / 5, game.largestArmyOwner is person,
                     *resources(*person.resources.values()), *prices(frozenset(person.harbors)), *incomes[person.id], *reachable[person.id],
                     *(game.forced.count((person, move)) / 2 for move in PENDING_MOVES)]
    return features

@lru_cache(maxsize=10000)
def resources(*amounts):
    """How many cards of each kind, how many in all and how many are missing for each purchase"""
    owned = dict(zip(RESOURCES, amounts))
    missing = (sum(max(0, amount - owned[resource]) for resource, amount in cost.items()) for cost in COSTS.values())
    return [*(amount / 5 for amount in amounts), sum(amounts) / 10, *(cards / 5 for cards in missing)]

@lru_cache
def prices(harbors):
    return [(2 if resource in harbors else 3 if "3:1" in harbors else 4) / 4 for resource in RESOURCES]

@lru_cache
def income(places, robber, buildings):
    """For each player, how much of each resource arrives on average and how much is blocked by the robber"""
    amounts = {id: dict.fromkeys((*RESOURCES, "desert", "blocked"), 0) for id in (1, 2)}
    for place, (owner, level) in buildings:
        for tile in places[place].tiles:
            amounts[owner]["blocked" if tile is robber else tile.resource] += level * tile.likelihood / 10
    return {id: [amount for kind, amount in kinds.items() if kind != "desert"] for id, kinds in amounts.items()}

@lru_cache
def reachablePlaces(places, buildings, streets):
    """For each player, how much the best place for a colony would produce, among the ones that need no streets, one street and so on"""
    values, owners = placeValues(places), {place: owner for place, (owner, _) in buildings}
    taken = {place for id in owners for place in (id, *NEIGHBOURS[id])}
    best = {}
    for id in (1, 2):
        ends = {place for place, owner in owners.items() if owner == id}.union(*(edge for edge, owner in zip(EDGES, streets) if owner == id))
        reached, best[id] = set(), []
        for _ in range(MAX_DISTANCE + 1):
            best[id].append(max((values[place] for place in ends - taken), default=0))
            reached |= ends
            ends = {end for place in ends if owners.get(place, id) == id for edge, end in PLACE_LINKS[place] if end not in reached and streets[edge] is None}
    return best

@lru_cache
def placeValues(places):
    return [sum(tile.likelihood for tile in place.tiles) / 15 for place in places]
