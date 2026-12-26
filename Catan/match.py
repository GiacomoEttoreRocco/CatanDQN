from Catan.game import Game, Move

MAX_TURNS = 1000 # after these the game ends without a winner

def playMove(game, strategies):
    """The player who has to choose makes a move. Returns the player, the move and its parameter, that for the dice is the roll"""
    player, moves = game.player, game.choices()
    strategy = strategies[player.id - 1]
    move, parameter = strategy.choose(player, moves)
    assert parameter in moves[move], f"{strategy.name} chose an impossible move: {move.name} {parameter}"
    game.play(move, parameter)
    strategy.moveDone(player)
    return player, move, game.lastRoll if move == Move.RollDice else parameter

def playGame(strategies, checkpoint=120):
    """Plays a whole game. Returns it, together with the points of the players at the checkpoint turn or at the end if it comes first"""
    game = Game(len(strategies))
    points = None
    while game.winner is None and game.turn < MAX_TURNS:
        playMove(game, strategies)
        if points is None and (game.turn == checkpoint or game.winner):
            points = [player.points for player in game.players]
    for strategy in strategies:
        strategy.endGame(game.winner)
    return game, points
