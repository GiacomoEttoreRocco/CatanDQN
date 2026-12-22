import pygame
import pygame_gui
from Classes import Bank, Board
from Classes.staticUtilities import getActionId, tradesToId
from Command import commands
import Graphics.GameView as GameView
import Classes as c

class GameController:

    def __init__(self, playerStrategies, idEpisode, speed=True, withGraphics=False) -> None:

        self.idEpisode = idEpisode 

        self.speed = speed
        self.withGraphics = withGraphics
        self.playerStrategies = playerStrategies
        self.game = c.Game.Game(len(playerStrategies)) 

        for player, strategy in zip(self.game.players, self.playerStrategies):
            # print("Riga 32 gamecontroller:", strategy)
            player.strategy = strategy

        if self.withGraphics:
            self.view = GameView.GameView(self.game, self.game.ctr)
        else:
            self.view = None

    def reset(self):
        self.resetAndResetStrategies(self.playerStrategies)

    def resetAndResetStrategies(self, newStrat):
        self.closeEpisode()
        c.Board.Board().reset()
        c.Bank.Bank().reset()
        self.game.reset()
        self.playerStrategies = newStrat
        for player, strategy in zip(self.game.players, self.playerStrategies):
            player.strategy = strategy
            player.reset()

    def closeEpisode(self):
        winnerId = next((player.id for player in self.game.players if player._victoryPoints >= 15), None)
        for strategy in self.playerStrategies:
            for name in ("macroDQN", "streetDQN", "colonyDQN", "tradeDQN"):
                if(hasattr(strategy, name)):
                    getattr(strategy, name).endGame(winnerId)

    def getState(self, player):
        if("GNN" in player.strategy.name() or "GCN" in player.strategy.name()):
            return Board.Board().boardStateGraph(player), player.globalStateTensor()
        return self.game.getTotalState(player)

    def executeWithDeltaReward(self, player, action, thingNeeded, onlyPassTurn):
        actionId = getActionId(action).value
        strategy = player.strategy
        rlFlag = "RL" in strategy.name() and not onlyPassTurn

        if(rlFlag): 
            previousState = self.getState(player)

        self.game.ctr.execute(action(player, thingNeeded))

        reward = player._victoryPoints

        if(player._victoryPoints >= 15):
            reward = 100 #

        if(self.game.actualTurn > 120):
            reward = reward * ((0.99)**(self.game.actualTurn-120)) # this was magic

        if(rlFlag): 
            # The negative ones are not chosen by the macro network. PassTurn (0) is left out because the reward is the score:
            # passing would be worth as much as any other move and the agent would learn to do nothing
            if(actionId > 0):
                strategy.macroDQN.saveInMemory(previousState, actionId, reward, player.id)
            if("HIER" in strategy.name()):
                if(actionId in (2, -6, -2, 8)):
                    strategy.streetDQN.saveInMemory(previousState, list(Board.Board().edges.keys()).index(thingNeeded), player.longestStreet(), player.id)
                if(actionId in (3, -3, -1)):
                    strategy.colonyDQN.saveInMemory(previousState, Board.Board().places.index(thingNeeded), reward, player.id)
                if(actionId == 5): 
                    strategy.tradeDQN.saveInMemory(previousState, tradesToId(thingNeeded), reward, player.id)

        if(actionId == -1 or actionId == -3):
            comm, thingN = strategy.chooseParameters(commands.PlaceInitialStreetCommand, player)
            self.executeWithDeltaReward(player, comm, thingN , onlyPassTurn)

    def decisionManagerGUI(self, player):
        if(not self.speed and self.withGraphics):
            event = pygame.event.wait()
            if event.type == pygame_gui.UI_BUTTON_PRESSED:
                if(event.ui_element == self.view.undoButton):
                    self.game.ctr.undo()
                elif(event.ui_element == self.view.redoButton):
                    self.game.ctr.redo()
                elif(event.ui_element == self.view.doButton):
                    action, thingNeeded, onlyPassTurn = player.bestAction()
                    # print("Riga 123 game controller: ", action)
                    self.executeWithDeltaReward(player, action, thingNeeded, onlyPassTurn) 
                elif(event.ui_element == self.view.stack.scroll_bar.bottom_button):
                    self.view.stack.scroll_bar.set_scroll_from_start_percentage(self.view.stack.scroll_bar.start_percentage+0.1)
                elif(event.ui_element == self.view.stack.scroll_bar.top_button):
                    self.view.stack.scroll_bar.set_scroll_from_start_percentage(self.view.stack.scroll_bar.start_percentage-0.1)
                else:
                    print("Nothing clicked")
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    print("Escape")
                    print("Quitting")
            self.view.updateGameScreen()
            self.view.manager.process_events(event) 
        else:
            events = pygame.event.get()
            action, thingNeeded, onlyPassTurn = player.bestAction()
            self.executeWithDeltaReward(player, action, thingNeeded, onlyPassTurn)


    def decisionManagerNonGUI(self, player):
        action, thingNeeded, onlyPassTurn = player.bestAction()
        self.executeWithDeltaReward(player, action, thingNeeded, onlyPassTurn)

    def decisionManager(self, player):
        if(self.withGraphics):
            self.decisionManagerGUI(player)
            self.view.updateGameScreen()
        else:
            self.decisionManagerNonGUI(player)

    def playGame(self):    
        if(self.withGraphics):
            GameView.GameView.setupAndDisplayBoard(self.view)
            GameView.GameView.setupPlaces(self.view)
            GameView.GameView.updateGameScreen(self.view)
        self.game.actualTurn = 0       
        reverseTurnOffSet = [*list(range(self.game.nplayers)), *list(reversed(range(self.game.nplayers)))]
        while True:
            if(self.game.actualTurn < self.game.nplayers*2):
                playerTurn = self.game.players[reverseTurnOffSet[self.game.actualTurn]] 
                self.decisionManager(playerTurn)
                # print("Tensor state initial phase: \n")    
                # print("Board state: ", self.game.getBoardState(playerTurn))
                # print("Player state: ", self.game.getPlayerGlobalFeaturesState(playerTurn))
            else:
                playerTurn = self.game.players[self.game.actualTurn%self.game.nplayers]
                self.decisionManager(playerTurn)
                if(playerTurn._victoryPoints >= 15): # max length
                    print(f'Winner: {playerTurn.id}, Agent: {playerTurn.strategy.name()}\n')
                    # self.plotVictoryPoints(playerTurn._victoryPoints, playerTurn.id)
                    return playerTurn
                if(self.game.actualTurn > 1000):
                    print("ah")
                    return playerTurn
            # self.plotVictoryPoints(playerTurn._victoryPoints, playerTurn.id)
            #################################################################
    def playGameForTraining(self):   
        toReturn = []

        if(self.withGraphics):
            GameView.GameView.setupAndDisplayBoard(self.view)
            GameView.GameView.setupPlaces(self.view)
            GameView.GameView.updateGameScreen(self.view)
        self.game.actualTurn = 0       
        reverseTurnOffSet = [*list(range(self.game.nplayers)), *list(reversed(range(self.game.nplayers)))]
        while True:
            if(self.game.actualTurn < self.game.nplayers*2):
                playerTurn = self.game.players[reverseTurnOffSet[self.game.actualTurn]] 
                self.decisionManager(playerTurn)
            else:
                playerTurn = self.game.players[self.game.actualTurn%self.game.nplayers]
                self.decisionManager(playerTurn)
                # if(playerTurn._victoryPoints >= 10 or self.game.actualTurn >= 1000): 
                if(playerTurn._victoryPoints >= 15 or self.game.actualTurn >= 1000): 
                    for player in self.game.players:
                        if(len(toReturn) < 2):
                            toReturn.append(player._victoryPoints)
                        if("RL" in player.strategy.name()):
                            player.strategy.epsDecay()
                            print("("+str(player._victoryPoints), end=')', flush = True)
                    return toReturn
                
                if(self.game.actualTurn == 120): 
                    for player in self.game.players:
                        if(len(toReturn) < 2):
                            toReturn.append(player._victoryPoints)
                        # if("RL" in player.strategy.name()):
                        #     print("("+str(player._victoryPoints), end=')', flush = True)
                            

                
    def playTurnamentGame(self):    
        if(self.withGraphics):
            GameView.GameView.setupAndDisplayBoard(self.view)
            GameView.GameView.setupPlaces(self.view)
            GameView.GameView.updateGameScreen(self.view)
        self.game.actualTurn = 0       
        reverseTurnOffSet = [*list(range(self.game.nplayers)), *list(reversed(range(self.game.nplayers)))]
        pointsAt100 = []
        pointsAtFinal = []
        saved = False
        while True:
            if(self.game.actualTurn > 1000):
                return 0, pointsAt100, pointsAtFinal # nobody won
            if(self.game.actualTurn < self.game.nplayers*2):
                playerTurn = self.game.players[reverseTurnOffSet[self.game.actualTurn]] 
                self.decisionManager(playerTurn)
            else:
                playerTurn = self.game.players[self.game.actualTurn%self.game.nplayers]
                self.decisionManager(playerTurn)
                if(self.game.actualTurn == 121 and not saved): 
                    saved = True
                    for player in self.game.players:
                        pointsAt100.append(player._victoryPoints)
                if(playerTurn._victoryPoints >= 15):
                    # time.sleep(1000)
                    for player in self.game.players:
                        pointsAtFinal.append(player._victoryPoints)
                    return playerTurn.id, pointsAt100, pointsAtFinal

