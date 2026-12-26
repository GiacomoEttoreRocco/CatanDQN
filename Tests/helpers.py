from unittest import mock

from Catan.game import Game, Move

def newGame(nPlayers=2):
    """A game without the initial positions: the tests place what they need"""
    game = Game(nPlayers)
    game.forced.clear()
    return game

def newGameWithDesertOn(tile):
    game = newGame()
    while game.board.tiles[tile].resource != "desert":
        game = newGame()
    return game

def placeColonies(player, *places):
    for place in places:
        player.game.placeColony(player, player.game.board.places[place])

def placeStreets(player, *edges):
    for edge in edges:
        assert player.game.board.streets[edge] is None
        player.game.placeStreet(player, edge)

def give(player, **resources):
    for resource, amount in resources.items():
        player.game.give(player, resource, amount)

def roll(game, number):
    with mock.patch.object(game.dice, "roll", return_value=number):
        game.play(Move.RollDice)
