"""
Shows a game between two, three or four strategies, as if it were a video. For example:
    python watch.py heuristic Weights/FF-hier-vs-random/weights0-3000.pth

Keys: space to play or pause, the arrows or the mouse wheel to go back and forth by one move, home and end, esc to quit.
A click on the list of the moves or on the timeline goes to that move.
"""
import argparse
import pickle
import time
from dataclasses import dataclass

import pygame

from Catan.game import Game, Move
from Catan.match import MAX_TURNS, playMove
from Graphics.view import View
from RL.strategy import createStrategy

SPEEDS = (2, 5, 15, 50) # moves per second
KEYS = {pygame.K_SPACE: "play", pygame.K_LEFT: "previous", pygame.K_RIGHT: "next", pygame.K_HOME: "first", pygame.K_END: "last", pygame.K_ESCAPE: "quit"}

@dataclass
class Step:
    """A move and the situation after it"""
    playerId: int
    move: Move
    parameter: object
    turn: int
    points: list

class Recording:
    """A game played by the strategies, with its states after each move"""
    def __init__(self, strategies):
        self.strategies = strategies
        self.game = Game(len(strategies))
        self.states = [pickle.dumps(self.game)] # the initial one, then one for each step
        self.steps = []

    @property
    def finished(self):
        return self.game.winner is not None or self.game.turn >= MAX_TURNS

    def record(self, seconds):
        """Goes on with the game for a while"""
        end = time.perf_counter() + seconds
        while not self.finished and time.perf_counter() < end:
            player, move, parameter = playMove(self.game, self.strategies)
            self.steps.append(Step(player.id, move, parameter, self.game.turn, [player.points for player in self.game.players]))
            self.states.append(pickle.dumps(self.game))

    def gameAt(self, position):
        """The game after that number of moves"""
        return pickle.loads(self.states[position])

    def playAgainFrom(self, position):
        """Forgets what happened from there on: the dice and the strategies can make a different game"""
        self.game = self.gameAt(position)
        del self.states[position + 1:], self.steps[position:]

class Watcher:
    """What is shown of a recording and how it changes with the time, the keys and the mouse"""
    def __init__(self, strategies):
        self.view = View()
        self.strategies = strategies
        self.speed = SPEEDS[1]
        self.dragging = False # the timeline
        self.open = True
        self.newGame()

    def newGame(self):
        self.recording = Recording(self.strategies)
        self.position = 0 # the number of moves already shown, with decimals because it advances a little at every frame
        self.playing = True

    def run(self):
        clock = pygame.time.Clock()
        pygame.key.set_repeat(300, 40)
        while self.open:
            seconds = clock.tick(30) / 1000
            changing = self.playing or not self.recording.finished
            events = pygame.event.get()
            for event in events:
                self.handle(event)
            self.advance(seconds)
            if changing or events:
                self.view.draw(self.recording, int(self.position), self.playing, self.speed, pygame.mouse.get_pos())

    def advance(self, seconds):
        self.recording.record(0.01) # the game is played while it is being watched
        if self.playing:
            self.goTo(self.position + seconds * self.speed)
            self.playing = self.position < len(self.recording.steps) or not self.recording.finished

    def goTo(self, position):
        self.position = min(max(position, 0), len(self.recording.steps))

    def handle(self, event):
        if event.type == pygame.QUIT:
            self.do("quit")
        elif event.type == pygame.KEYDOWN and event.key in KEYS:
            self.do(KEYS[event.key])
        elif event.type == pygame.MOUSEWHEEL and event.y:
            self.do("previous" if event.y > 0 else "next")
        elif event.type == pygame.MOUSEBUTTONUP:
            self.dragging = False
        elif event.type == pygame.MOUSEMOTION and self.dragging:
            self.goTo(self.view.timelinePosition(self.view.toCanvas(event.pos), self.recording))
        elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
            self.click(self.view.toCanvas(event.pos))

    def click(self, point):
        button, row = self.view.buttonAt(point), self.view.rowAt(point, self.recording, int(self.position))
        if button:
            self.do(button)
        elif row is not None:
            self.goTo(row)
        elif self.view.isOnTimeline(point):
            self.dragging = True
            self.goTo(self.view.timelinePosition(point, self.recording))

    def do(self, action):
        match action:
            case "play":
                self.playing = not self.playing
                if self.recording.finished and self.position >= len(self.recording.steps):
                    self.position = 0 # from the beginning
            case "previous" | "next":
                self.playing = False
                self.goTo(int(self.position) + (1 if action == "next" else -1))
            case "first":
                self.goTo(0)
            case "last":
                self.goTo(len(self.recording.steps))
            case "speed":
                self.speed = SPEEDS[(SPEEDS.index(self.speed) + 1) % len(SPEEDS)]
            case "new":
                self.newGame()
            case "retry":
                self.recording.playAgainFrom(int(self.position))
                self.playing = True
            case "quit":
                self.open = False

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("strategies", nargs="+", help="from two to four among random, heuristic and files with the weights")
    args = parser.parse_args()
    if not 2 <= len(args.strategies) <= 4:
        parser.error("from two to four strategies are needed")
    Watcher([createStrategy(name) for name in args.strategies]).run()

if __name__ == "__main__":
    main()
