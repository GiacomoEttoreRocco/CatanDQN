import Classes as c
from Classes.Strategy.RanPlayer import RandomPlayer
from Command import commands

def board():
    return c.Board.Board()

def bank():
    return c.Bank.Bank()

def newGame(nPlayers=2):
    board().reset()
    bank().reset()
    game = c.Game.Game(nPlayers)
    for player in game.players:
        player.strategy = RandomPlayer()
    return game

def newGameWithDesertOn(tile):
    game = newGame()
    while board().tiles[tile].resource != "desert":
        game = newGame()
    return game

def placeColony(player, place):
    commands.PlaceInitialColonyCommand(player, board().places[place]).execute()

def placeStreets(player, *edges):
    for edge in edges:
        commands.PlaceFreeStreetCommand(player, edge).execute()
        commands.CheckLongestStreetCommand(player.game).execute()

def give(player, **resources):
    for resource, amount in resources.items():
        for _ in range(amount):
            commands.BankGiveResourceCommand(player, resource).execute()
