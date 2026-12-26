"""What the networks know of the game: a row of numbers with the places, the streets and the player who has to choose"""
from functools import lru_cache

import torch

from Catan.board import EDGES

RESOURCE_IDS = {"crop": 1, "iron": 2, "wood": 3, "clay": 4, "sheep": 5}
HARBOR_IDS = {None: 0, "3:1": 1, "crop": 2, "iron": 3, "wood": 4, "clay": 5, "sheep": 6}

PLACES = 54
PLACE_FEATURES = 11 # the owner, then resource, number and robber for each of the three tiles, then the harbor
PLAYER_FEATURES = 10
STATE_PARTS = [PLACES * PLACE_FEATURES, len(EDGES), PLAYER_FEATURES]

def encode(player):
    game = player.game
    features = fixedFeatures(game.board).copy()
    for place in game.board.places:
        if place.owner is not None:
            features[place.id * PLACE_FEATURES] = place.level if place.owner is player else -place.level
    if game.board.robber.resource != "desert":
        for place in game.board.robber.places:
            features[place.id * PLACE_FEATURES + 3 + 3 * producingTiles(place).index(game.board.robber)] = 1
    features += [-1 if owner is None else int(owner is player) for owner in game.board.streets.values()]
    features += [player.points, player.boughtCards, player.usedKnights, *(player.resources[resource] for resource in RESOURCE_IDS),
                 sum(opponent.resourceCount() for opponent in game.players if opponent is not player), int(game.diceRolled)]
    return torch.tensor([features], dtype=torch.float)

@lru_cache(maxsize=4)
def fixedFeatures(board):
    """The part of the places that never changes during a game, with zeros instead of owners and robber"""
    features = []
    for place in board.places:
        tiles = [[RESOURCE_IDS[tile.resource], tile.number, 0] for tile in producingTiles(place)]
        tiles += [[0, 0, 0]] * (3 - len(tiles))
        features += [0, *(feature for tile in tiles for feature in tile), HARBOR_IDS[place.harbor]]
    return features

def producingTiles(place):
    return [tile for tile in place.tiles if tile.resource != "desert"]
