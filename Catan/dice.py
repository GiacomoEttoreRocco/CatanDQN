import random
from collections import Counter

DECK = Counter({total: 6 - abs(total - 7) for total in range(2, 13)})

class BalancedDice:
    """
    The dice of Colonist: https://blog.colonist.io/designing-balanced-dice/ (the numbers come from the code linked there).

    The rolls are drawn from a deck with the 36 combinations of two dice. A total that came up recently is less likely,
    and so is a 7 for the player who has already rolled more of them than the others.
    """
    MIN_CARDS = 13 # with fewer cards left the deck is shuffled again
    MEMORY = 5 # how many rolls count as recent
    RECENT_PENALTY = 0.34 # for each time the total came up recently
    STREAK_PENALTY = 0.4 # for each 7 in a row by the same player

    def __init__(self, nPlayers):
        self.nPlayers = nPlayers
        self.deck = DECK
        self.recent = ()
        self.sevens = Counter() # by player
        self.streakPlayer = None # who rolled the last 7
        self.streak = 0 # how many of the last 7s are theirs

    def roll(self, playerId, total=None):
        """The total can be imposed, to see what would happen"""
        if total is None:
            weights = self.weights(playerId)
            total = random.choices(list(weights), list(weights.values()))[0]
        self.deck = Counter({**self.deck, total: self.deck[total] - 1})
        if self.deck.total() < self.MIN_CARDS:
            self.deck = DECK
        self.recent = (*self.recent, total)[-self.MEMORY:]
        if total == 7:
            self.sevens = self.sevens + Counter([playerId])
            self.streak = self.streak + 1 if playerId == self.streakPlayer else 1
            self.streakPlayer = playerId
        return total

    def weights(self, playerId):
        """How likely each total is, compared to the others"""
        weights = {total: cards * max(0, 1 - self.RECENT_PENALTY * self.recent.count(total)) for total, cards in self.deck.items()}
        weights[7] *= self.sevenFactor(playerId)
        return weights

    def sevenFactor(self, playerId):
        factor = 1
        if self.sevens.total() >= self.nPlayers: # with fewer the shares mean nothing
            share = self.sevens[playerId] / self.sevens.total()
            factor = 2 - share * self.nPlayers # 1 for a fair share: more for who rolled fewer of them, less for who rolled more
        factor += self.STREAK_PENALTY * (-self.streak if playerId == self.streakPlayer else self.streak)
        return min(max(factor, 0), 2)
