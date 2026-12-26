import random

from Catan.game import Move

class RandomStrategy:
    """Chooses everything at random. It is also the base of the other strategies"""
    name = "random"

    def choose(self, player, moves):
        """moves are the ones of game.choices(): returns one of them and one of its parameters"""
        move = self.chooseMove(player, list(moves))
        return move, self.chooseParameter(player, move, moves[move])

    def chooseMove(self, player, moves):
        return random.choice(moves)

    def chooseParameter(self, player, move, options):
        return random.choice(options)

    # The strategies that learn also need to know what happens afterwards

    def moveDone(self, player):
        pass

    def endGame(self, winner):
        pass

    def epsDecay(self):
        pass

class HeuristicStrategy(RandomStrategy):
    """The moves are random too, but the most important parameters are chosen with a criterion"""
    name = "heuristic"

    RESOURCE_VALUES = {"iron": 0.5, "crop": 0.5, "wood": 0.4, "clay": 0.4, "sheep": 0.3}

    def chooseParameter(self, player, move, options):
        game = player.game
        match move:
            case Move.PlaceColony | Move.PlaceCity:
                return max(options, key=lambda id: self.placeValue(game.board.places[id]))
            case Move.Discard: # what they have the most of
                return max(options, key=player.resources.get)
            case Move.UseMonopoly: # what the players have the most of
                return min(options, key=game.bank.get)
            case _:
                return super().chooseParameter(player, move, options)

    def placeValue(self, place):
        return sum(self.RESOURCE_VALUES[tile.resource] * 7 / (1 + abs(tile.number - 7)) for tile in place.tiles if tile.resource != "desert")
