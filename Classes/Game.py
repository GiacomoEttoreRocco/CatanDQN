import torch
import Classes.Player as Player
import Classes.Board as Board
import Classes.Bank as Bank
from Classes.Strategy.Strategy import Strategy
import Command.commands as commands
import Command.controller as controller

import random
import math
import os

class Game:
    def __init__(self, num_players):
        self.ctr = controller.ActionController()
        self.dummy = Player.Player(0, self, Strategy)
        self.dummy.victoryPoints = 4
        self.nplayers = num_players
        self.players = [Player.Player(i+1, self, None) for i in range(0, num_players)]
        self.largestArmyPlayer = self.dummy
        self.longestStreetOwner = self.dummy
        self.longestStreetLength = 4
        self.tmpVisitedEdges = []
        self.dices = [self.rollDice() for _ in range(1200)]
        self.actualTurn = 0
        self.currentTurnPlayer = self.players[0] #self.dummy
        
    def reset(self):
        self.dummy = Player.Player(0, self, Strategy)
        self.dummy.victoryPoints = 4
        self.ctr.reset()
        self.largestArmyPlayer = self.dummy
        self.longestStreetOwner = self.dummy
        self.longestStreetLength = 4
        self.tmpVisitedEdges = []
        self.dices = [self.rollDice() for _ in range(1200)]
        self.actualTurn = 0
        self.currentTurnPlayer = None

    def rollDice(self): 
        return random.randint(1,6) + random.randint(1,6)    

    def largestArmy(self):
        max = self.largestArmyPlayer.usedKnights
        belonger = self.largestArmyPlayer
        for p in self.players:
            if(p.usedKnights >= 3 and p.usedKnights > max):
                max = p.usedKnights 
                belonger = p
        return belonger

    def longestStreetPlayer(self):
        lengths = [p.longestStreet() for p in self.players]
        maxLength = max(lengths)
        candidates = [p for p, length in zip(self.players, lengths) if length == maxLength]
        if(maxLength >= 5):
            if(self.longestStreetOwner in candidates): # in case of a tie the owner does not change
                return self.longestStreetOwner, maxLength
            if(len(candidates) == 1):
                return candidates[0], maxLength
        return self.dummy, 4 # nobody has it

    def getTotalState(self, player):
        boardState = Board.Board().boardStateTensor(player)
        playerState = player.globalStateTensor().squeeze()
        state = torch.cat((boardState, playerState), dim=0).unsqueeze(0)
        return state
