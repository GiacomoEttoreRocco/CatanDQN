import os
import random
import unittest

os.environ["SDL_VIDEODRIVER"] = "dummy" # without a real window
import pygame

from Catan.game import CARDS, POINT_CARDS, Move
from Catan.strategies import HeuristicStrategy, RandomStrategy
from Graphics.view import BUTTONS, CHART, HEIGHT, SHARPNESS, SIDEBAR, WIDTH, View, describe, describeCards, font
from helpers import newGame
from watch import SPEEDS, Recording, Watcher

def newRecording(nPlayers=2):
    random.seed(nPlayers)
    recording = Recording([RandomStrategy(), HeuristicStrategy(), RandomStrategy(), HeuristicStrategy()][:nPlayers])
    while not recording.finished:
        recording.record(1)
    return recording

class TestRecording(unittest.TestCase):
    def testStates(self):
        recording = newRecording()
        self.assertEqual(len(recording.states), len(recording.steps) + 1)
        self.assertEqual([player.points for player in recording.states[0].players], [0, 0])
        for position in range(1, len(recording.states), 7):
            step, before, after = recording.steps[position - 1], recording.states[position - 1], recording.states[position]
            self.assertEqual(step.playerId, before.player.id)
            self.assertIn(step.move, before.choices())
            self.assertEqual((step.turn, step.points), (after.turn, [player.points for player in after.players]))
            if step.move == Move.RollDice:
                self.assertEqual(step.parameter, after.lastRoll)
        self.assertIsNotNone(recording.states[len(recording.steps)].winner)

    def testPlayAgain(self):
        recording = newRecording()
        states, steps = recording.states[:101], recording.steps[:100]
        previous = recording.steps[100:]
        recording.playAgainFrom(100)
        self.assertEqual((recording.states, recording.steps), (states, steps))
        self.assertFalse(recording.finished)
        while not recording.finished:
            recording.record(1)
        self.assertEqual((recording.states[:101], recording.steps[:100]), (states, steps))
        self.assertNotEqual(recording.steps[100:], previous)

class TestView(unittest.TestCase):
    def testDrawsEveryKindOfMove(self):
        view = View()
        for nPlayers in (2, 3, 4):
            recording = newRecording(nPlayers)
            positions = {step.move: position for position, step in enumerate(recording.steps, 1)} # the last time of each move
            if nPlayers == 2:
                self.assertEqual(set(positions), set(Move))
            pictures = set()
            for position in (0, *positions.values(), len(recording.steps)):
                view.draw(recording, position)
                pictures.add(pygame.image.tobytes(view.window, "RGB"))
            self.assertGreaterEqual(len(pictures), len(positions))

    def testDescriptions(self):
        recording = newRecording()
        for step in recording.steps:
            self.assertNotRegex(describe(step), "[{}]|None")

    def testCards(self):
        player = newGame().players[0]
        self.assertEqual(describeCards(player), "no cards")
        player.cards.update({Move.UseKnight: 1})
        player.newCards.update({Move.UseKnight: 1, Move.UseYearOfPlenty: 1})
        self.assertEqual(describeCards(player), "knight ×2, plenty")
        player.cards.update(CARDS)
        player.pointCards = POINT_CARDS
        View() # it starts pygame
        self.assertLessEqual(font(12, False).size(describeCards(player))[0] / SHARPNESS, SIDEBAR.width - 52) # they always fit in the box

class TestWatcher(unittest.TestCase):
    def setUp(self):
        random.seed(0)
        self.watcher = Watcher([RandomStrategy(), HeuristicStrategy()])
        while not self.watcher.recording.finished:
            self.watcher.advance(0)
        self.last = len(self.watcher.recording.steps)

    def toWindow(self, point):
        area = self.watcher.view.area()
        return tuple(round(area[i] + point[i] * area.width / WIDTH) for i in range(2))

    def click(self, point):
        for kind in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP):
            self.watcher.handle(pygame.event.Event(kind, button=1, pos=self.toWindow(point)))

    def press(self, key):
        self.watcher.handle(pygame.event.Event(pygame.KEYDOWN, key=key))

    def testTimePasses(self):
        watcher = self.watcher
        self.assertTrue(watcher.playing)
        for _ in range(30):
            watcher.advance(1 / 30)
        self.assertAlmostEqual(watcher.position, watcher.speed)
        watcher.goTo(self.last - 1)
        watcher.advance(1)
        self.assertEqual((watcher.position, watcher.playing), (self.last, False)) # it stops at the end
        self.press(pygame.K_SPACE)
        self.assertEqual((watcher.position, watcher.playing), (0, True)) # and starts again from the beginning

    def testButtons(self):
        watcher = self.watcher
        def click(name):
            self.click(BUTTONS[name].center)
            return watcher.position, watcher.playing
        watcher.goTo(10.4)
        self.assertEqual(click("play"), (10.4, False))
        self.assertEqual(click("next"), (11, False))
        self.assertEqual(click("previous"), (10, False))
        self.assertEqual(click("play"), (10, True))
        self.assertEqual(click("first"), (0, True))
        speeds = [watcher.speed]
        while len(speeds) < len(SPEEDS) + 1:
            click("speed")
            speeds.append(watcher.speed)
        self.assertEqual((set(speeds), speeds[0]), (set(SPEEDS), speeds[-1]))
        watcher.goTo(50)
        recording = watcher.recording
        self.assertEqual((click("retry"), len(recording.steps)), ((50, True), 50))
        click("new")
        self.assertIsNot(watcher.recording, recording)
        self.assertEqual((watcher.position, len(watcher.recording.steps)), (0, 0))

    def testKeysAndWheel(self):
        watcher = self.watcher
        self.press(pygame.K_END)
        self.assertEqual(watcher.position, self.last)
        self.press(pygame.K_RIGHT)
        self.assertEqual(watcher.position, self.last)
        self.press(pygame.K_LEFT)
        self.assertEqual(watcher.position, self.last - 1)
        self.press(pygame.K_HOME)
        self.press(pygame.K_LEFT)
        self.assertEqual(watcher.position, 0)
        for y, expected in ((-1, 1), (-1, 2), (1, 1)):
            watcher.handle(pygame.event.Event(pygame.MOUSEWHEEL, y=y))
            self.assertEqual(watcher.position, expected)
        self.press(pygame.K_a) # nothing
        self.assertTrue(watcher.open)
        self.press(pygame.K_ESCAPE)
        self.assertFalse(watcher.open)

    def testTimeline(self):
        watcher = self.watcher
        def mouse(kind, x, y=CHART.centery):
            watcher.handle(pygame.event.Event(kind, button=1, pos=self.toWindow((x, y))))
            return watcher.position
        self.assertAlmostEqual(mouse(pygame.MOUSEBUTTONDOWN, CHART.centerx), self.last / 2, delta=self.last / 300)
        self.assertEqual(mouse(pygame.MOUSEMOTION, WIDTH, 10), self.last) # also outside, until the button is released
        self.assertEqual(mouse(pygame.MOUSEMOTION, 0), 0)
        mouse(pygame.MOUSEBUTTONUP, 0)
        self.assertEqual(mouse(pygame.MOUSEMOTION, CHART.centerx), 0)

    def testList(self):
        watcher = self.watcher
        for start in (0, 200, self.last):
            watcher.goTo(start)
            rows = watcher.view.rows(watcher.recording, start)
            self.assertIn(max(start, 1), [number for number, _ in rows])
            self.assertTrue(all(rect.bottom <= HEIGHT for _, rect in rows))
            number, rect = rows[3]
            self.click(rect.center)
            self.assertEqual(watcher.position, number)

    def testOtherWindowSizes(self):
        for size in ((640, 400), (1500, 700), (500, 900)):
            self.watcher.view.window = pygame.display.set_mode(size, pygame.RESIZABLE)
            area = self.watcher.view.area()
            self.assertAlmostEqual(area.width / area.height, WIDTH / HEIGHT, delta=0.01)
            self.assertTrue(self.watcher.view.window.get_rect().contains(area))
            self.watcher.view.draw(self.watcher.recording, 100)
            self.watcher.goTo(0)
            self.click(BUTTONS["next"].center)
            self.assertEqual(self.watcher.position, 1)

    def testRun(self):
        pygame.event.clear()
        for key in (pygame.K_END, pygame.K_LEFT, pygame.K_ESCAPE):
            pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=key))
        self.watcher.run()
        self.assertEqual(self.watcher.position, self.last - 1)
