"""The board: 19 tiles, 54 places for the colonies and 72 edges for the streets"""
import random
from dataclasses import dataclass, field

RESOURCES = ("wood", "clay", "crop", "sheep", "iron")
TILE_RESOURCES = ["wood"]*4 + ["crop"]*4 + ["sheep"]*4 + ["iron"]*3 + ["clay"]*3 + ["desert"]
NUMBERS = [2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12]
HARBORS = [*RESOURCES, "3:1", "3:1", "3:1", "3:1"] # the first ones trade 2:1 their resource

# The places are numbered row by row from the top left.
# For each row of tiles: the first place above it, the first place below it and how many tiles it has
TILE_ROWS = ((0, 8, 3), (7, 17, 4), (16, 27, 5), (28, 38, 4), (39, 47, 3))

# The corners of each tile: top left, top, top right, bottom left, bottom, bottom right
TILE_PLACES = [tuple(first + 2*i + corner for first in (above, below) for corner in range(3))
               for above, below, length in TILE_ROWS for i in range(length)]

def edgesAround(tilePlaces):
    topLeft, top, topRight, bottomLeft, bottom, bottomRight = tilePlaces
    return [(topLeft, top), (top, topRight), (topRight, bottomRight), (bottom, bottomRight), (bottomLeft, bottom), (topLeft, bottomLeft)]

EDGES = sorted({edge for places in TILE_PLACES for edge in edgesAround(places)})
COAST = [edge for edge in EDGES if sum(set(edge) <= set(places) for places in TILE_PLACES) == 1]
PLACE_EDGES = [[edge for edge in EDGES if place in edge] for place in range(54)]
NEIGHBOURS = [[sum(edge) - place for edge in edges] for place, edges in enumerate(PLACE_EDGES)]

@dataclass(eq=False)
class Tile:
    id: int
    resource: str
    number: int | None # None for the desert
    places: list = field(default_factory=list, repr=False)

    @property
    def likelihood(self):
        """How many of the 36 rolls of two dice make it produce"""
        return 6 - abs(self.number - 7) if self.number else 0

@dataclass(eq=False)
class Place:
    id: int
    harbor: str | None = None
    tiles: list = field(default_factory=list, repr=False)

class Board:
    """The map (tiles, places and harbors), that never changes, and what is on it (robber, streets and buildings)"""
    def __init__(self):
        numbers = random.sample(NUMBERS, len(NUMBERS))
        self.tiles = tuple(Tile(id, resource, None if resource == "desert" else numbers.pop())
                           for id, resource in enumerate(random.sample(TILE_RESOURCES, len(TILE_RESOURCES))))
        self.places = tuple(Place(id) for id in range(54))
        for tile in self.tiles:
            for id in TILE_PLACES[tile.id]:
                tile.places.append(self.places[id])
                self.places[id].tiles.append(tile)
        self.harbors = self.chooseHarbors()
        for edge, harbor in self.harbors.items():
            for id in edge:
                self.places[id].harbor = harbor
        self.robber = next(tile for tile in self.tiles if tile.resource == "desert")
        self.streets = dict.fromkeys(EDGES) # the id of the owner of each one
        # For each place that is taken, the id of the owner and the level: 1 for a colony, 2 for a city.
        # The level is also how many points it is worth and how much it produces
        self.buildings = {}

    def chooseHarbors(self):
        """Two harbors can't be next to each other. Some orders of the edges leave no room for all of them: then it tries another one"""
        while True:
            edges, tooClose = [], set()
            for edge in random.sample(COAST, len(COAST)):
                if len(edges) < len(HARBORS) and not tooClose & set(edge):
                    edges.append(edge)
                    tooClose.update(NEIGHBOURS[edge[0]], NEIGHBOURS[edge[1]])
            if len(edges) == len(HARBORS):
                return dict(zip(edges, random.sample(HARBORS, len(HARBORS))))

    def isFree(self, id):
        """Whether a colony can be placed: there must be nothing on the place and on the ones next to it"""
        return id not in self.buildings and not any(place in self.buildings for place in NEIGHBOURS[id])
