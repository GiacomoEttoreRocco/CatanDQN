"""Draws a recording: the board, the players, the moves and the timeline"""
import math
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

# Without this Windows enlarges the window by itself, and everything becomes blurred
os.environ.setdefault("SDL_WINDOWS_DPI_AWARENESS", "permonitorv2")
import pygame
from pygame import Color, Rect, Vector2

from Catan.board import RESOURCES, TILE_PLACES, TILE_ROWS
from Catan.game import POINT_CARD, POINTS_TO_WIN, Move

WIDTH, HEIGHT = 1280, 800 # the window can have any size: these are the units of everything that is drawn
SHARPNESS = 2 # everything is drawn so many times bigger and then reduced, to have smooth edges
BOARD = Rect(0, 0, 920, 660)
CONTROLS = Rect(0, 660, 920, 140)
CHART = Rect(244, 684, 640, 92)
SIDEBAR = Rect(920, 0, 360, 800)
ROW_HEIGHT = 24 # in the list of the moves

BACKGROUND, PANEL, BUTTON = "#10151c", "#1a212b", "#2a3441"
TEXT, MUTED = "#e9eef5", "#8a97a8"
SEA, SHALLOWS, SAND = "#1f6489", "#2f7fa8", "#ecdcae"
OUTLINE = "#1b1f26"
PLAYER_COLORS = {1: "#e5383b", 2: "#2f7df0", 3: "#ffc53d", 4: "#f4f6f8"} # different for colour-blind people too
TILE_COLORS = {"wood": "#3f8f55", "clay": "#c9683f", "crop": "#ecc04a", "sheep": "#a5d46a", "iron": "#97a3b3", "desert": "#e2cb91"}

TILE_SIZE = 63 # from the center to a corner
HALF_WIDTH = math.sqrt(3) / 2
# In the order of TILE_PLACES: top left, top, top right, bottom left, bottom, bottom right
CORNERS = [Vector2(x, y) * TILE_SIZE for x, y in ((-HALF_WIDTH, -0.5), (0, -1), (HALF_WIDTH, -0.5), (-HALF_WIDTH, 0.5), (0, 1), (HALF_WIDTH, 0.5))]
TILE_CENTERS = [Vector2(BOARD.centerx + (2 * i - length + 1) * HALF_WIDTH * TILE_SIZE, BOARD.centery + 8 + (row - 2) * 1.5 * TILE_SIZE)
                for row, (_, _, length) in enumerate(TILE_ROWS) for i in range(length)]
PLACE_POSITIONS = {place: center + corner for center, places in zip(TILE_CENTERS, TILE_PLACES) for place, corner in zip(places, CORNERS)}

COLONY = [(-11, 10), (-11, -2), (0, -13), (11, -2), (11, 10)]
CITY = [(-17, 13), (-17, -7), (-8, -17), (1, -7), (1, -2), (17, -2), (17, 13)]

BUTTONS = {"first": Rect(20, 682, 42, 40), "previous": Rect(68, 682, 42, 40), "play": Rect(116, 682, 42, 40), "next": Rect(164, 682, 42, 40),
           "speed": Rect(20, 730, 90, 24), "new": Rect(116, 730, 90, 24), "retry": Rect(20, 760, 186, 24)}

MOVE_TEXTS = {Move.PassTurn: "passes the turn", Move.RollDice: "rolls {}", Move.BuyCard: "buys a card", Move.PlaceStreet: "builds a street",
              Move.PlaceColony: "builds a colony", Move.PlaceCity: "builds a city", Move.TradeBank: "trades {1} for {0}", Move.UseKnight: "uses a knight",
              Move.UseMonopoly: "takes all the {}", Move.UseRoadBuilding: "gets two streets", Move.UseYearOfPlenty: "gets {0} and {1}",
              Move.InitialColony: "places a colony", Move.InitialStreet: "places a street", Move.FreeStreet: "places a free street",
              Move.Discard: "discards {}", Move.MoveRobber: "moves the robber"}
CARD_NAMES = {Move.UseKnight: "knight", Move.UseMonopoly: "monopoly", Move.UseRoadBuilding: "roads", Move.UseYearOfPlenty: "plenty", POINT_CARD: "point"}

STREET_MOVES = (Move.PlaceStreet, Move.InitialStreet, Move.FreeStreet)
BUILDING_MOVES = (Move.PlaceColony, Move.InitialColony, Move.PlaceCity)

def describe(step):
    parameters = step.parameter if isinstance(step.parameter, tuple) else (step.parameter,)
    return MOVE_TEXTS[step.move].format(*parameters)

def describeCards(player):
    cards = player.cards + player.newCards + Counter({POINT_CARD: player.pointCards})
    return ", ".join(sorted(CARD_NAMES[card] + (f" ×{amount}" if amount > 1 else "") for card, amount in cards.items())) or "no cards"

@lru_cache
def font(size, bold):
    # Asking for the normal Segoe UI gives its light version, that is hard to read
    names = "segoeui" if bold else "segoeuivariable,tahoma"
    return pygame.font.SysFont(names + ",helveticaneue,dejavusans", size * SHARPNESS, bold)

@lru_cache
def icon(name, size):
    return pygame.image.load_sized_svg(Path(__file__).parent / "icons" / f"{name}.svg", (size * SHARPNESS, size * SHARPNESS))

class Canvas:
    """Where to draw, with the coordinates of the window whatever its real size is"""
    def __init__(self, width, height):
        self.surface = pygame.Surface((width * SHARPNESS, height * SHARPNESS))

    def polygon(self, points, color):
        pygame.draw.polygon(self.surface, color, [Vector2(point) * SHARPNESS for point in points])

    def circle(self, center, radius, color):
        pygame.draw.circle(self.surface, color, Vector2(center) * SHARPNESS, radius * SHARPNESS)

    def line(self, start, end, width, color):
        """With round ends"""
        start, end = Vector2(start), Vector2(end)
        side = (end - start).normalize().rotate(90) * width / 2
        self.polygon([start + side, end + side, end - side, start - side], color)
        for point in (start, end):
            self.circle(point, width / 2, color)

    def outline(self, points, width, color):
        for start, end in zip(points, [*points[1:], points[0]]):
            self.line(start, end, width, color)

    def rect(self, rect, color, radius=6):
        pygame.draw.rect(self.surface, color, Rect(*(SHARPNESS * x for x in rect)), border_radius=radius * SHARPNESS)

    def text(self, text, position, size=14, color=TEXT, bold=False, anchor="midleft"):
        """Returns the space it takes"""
        image = font(size, bold).render(str(text), True, color)
        self.surface.blit(image, image.get_rect(**{anchor: Vector2(position) * SHARPNESS}))
        return image.get_width() / SHARPNESS

    def icon(self, name, center, size):
        self.surface.blit(icon(name, size), (Vector2(center) - Vector2(size / 2)) * SHARPNESS)

def hexagon(center, scale):
    return [center + CORNERS[i] * scale for i in (0, 1, 2, 5, 4, 3)]

class View:
    def __init__(self):
        pygame.init()
        pygame.display.set_caption("Catan")
        pygame.display.set_icon(icon("sheep", 32))
        screenWidth, screenHeight = pygame.display.get_desktop_sizes()[0]
        scale = 0.85 * min(screenWidth / WIDTH, screenHeight / HEIGHT)
        self.window = pygame.display.set_mode((int(WIDTH * scale), int(HEIGHT * scale)), pygame.RESIZABLE)
        self.canvas = Canvas(WIDTH, HEIGHT)
        self.board = Canvas(*BOARD.size) # the part that never changes during a game
        self.boardOf = None # which game it is about

    ######################### FROM THE WINDOW #########################

    def area(self):
        """The part of the window in which it draws, to keep the proportions"""
        width, height = self.window.get_size()
        scale = min(width / WIDTH, height / HEIGHT)
        area = Rect(0, 0, round(WIDTH * scale), round(HEIGHT * scale))
        area.center = (width // 2, height // 2)
        return area

    def toCanvas(self, position):
        area = self.area()
        return (Vector2(position) - area.topleft) * WIDTH / area.width

    def buttonAt(self, point):
        return next((name for name, rect in BUTTONS.items() if rect.collidepoint(point)), None)

    def isOnTimeline(self, point):
        return CHART.inflate(20, 30).collidepoint(point)

    def timelinePosition(self, point, recording):
        """The nearest position to a point, that can also be outside of the timeline"""
        return round(min(max((point[0] - CHART.x) / CHART.width, 0), 1) * len(recording.steps))

    def rowAt(self, point, recording, position):
        return next((number for number, rect in self.rows(recording, position) if rect.collidepoint(point)), None)

    def rows(self, recording, position):
        """The visible part of the list of the moves, with the current one in the middle when it is possible: their numbers and places"""
        top = 8 + len(recording.strategies) * 140
        visible = (HEIGHT - top - 8) // ROW_HEIGHT
        first = max(min(position - visible // 2, len(recording.steps) - visible + 1), 1)
        return [(number, Rect(SIDEBAR.x + 12, top + ROW_HEIGHT * i, SIDEBAR.width - 24, ROW_HEIGHT))
                for i, number in enumerate(range(first, min(first + visible, len(recording.steps) + 1)))]

    ######################### DRAWING #########################

    def draw(self, recording, position, playing=False, speed=5, mouse=(0, 0)):
        """position is the number of moves that have already been made"""
        game = recording.gameAt(position)
        step = recording.steps[position - 1] if position else None
        hovered = self.toCanvas(mouse)
        self.canvas.surface.fill(BACKGROUND)
        self.drawBoard(recording, game, step)
        self.drawTitle(game, step)
        self.drawControls(recording, position, playing, speed, hovered)
        for player, strategy in zip(game.players, recording.strategies):
            self.drawPlayer(game, player, strategy)
        self.drawMoves(recording, position, hovered)
        area = self.area()
        self.window.fill(BACKGROUND)
        self.window.blit(pygame.transform.smoothscale(self.canvas.surface, area.size), area)
        pygame.display.flip()

    def drawBoard(self, recording, game, step):
        if self.boardOf is not recording.states[0]:
            self.boardOf = recording.states[0]
            self.drawIsland(game.board)
        canvas = self.canvas
        canvas.surface.blit(self.board.surface, (0, 0))
        move, parameter = (step.move, step.parameter) if step else (None, None)
        robber = game.board.robber
        for tile in game.board.tiles:
            produces = move == Move.RollDice and tile.number == parameter and tile is not robber
            if produces or move == Move.MoveRobber and tile is robber:
                canvas.polygon(hexagon(TILE_CENTERS[tile.id], 1), "white")
                self.drawTile(canvas, tile)
        self.drawTile(canvas, robber, blocked=True)
        canvas.icon("robber", TILE_CENTERS[robber.id] + (0 if robber.number is None else 32, 14), 38)
        for edge, owner in game.board.streets.items():
            if owner:
                a, b = (PLACE_POSITIONS[place] for place in edge)
                start, end = a.lerp(b, 0.2), b.lerp(a, 0.2)
                if move in STREET_MOVES and edge == parameter:
                    canvas.line(start, end, 20, "white")
                canvas.line(start, end, 14, OUTLINE)
                canvas.line(start, end, 9, PLAYER_COLORS[owner.id])
        for place in game.board.places:
            if place.owner:
                self.drawBuilding(place, move in BUILDING_MOVES and place.id == parameter)

    def drawIsland(self, board):
        canvas = self.board
        canvas.surface.fill(SEA)
        for width, color in ((50, SHALLOWS), (17, SAND)): # wide enough to fill the gaps between the tiles too
            for center in TILE_CENTERS:
                canvas.outline(hexagon(center, 1), width, color)
        for tile in board.tiles:
            self.drawTile(canvas, tile)
        for edge, harbor in board.harbors.items():
            self.drawHarbor(edge, harbor)

    def drawTile(self, canvas, tile, blocked=False):
        center = TILE_CENTERS[tile.id]
        color = Color(TILE_COLORS[tile.resource]).lerp("black", 0.4 if blocked else 0)
        canvas.polygon(hexagon(center + (0, 3), 0.92), color.lerp("black", 0.25)) # its thickness
        canvas.polygon(hexagon(center, 0.92), color)
        canvas.icon(tile.resource, center + (0, -20 if tile.number else -12), 46)
        if tile.number:
            token = center + (0, 24)
            canvas.circle(token + (0, 2), 18, color.lerp("black", 0.35))
            canvas.circle(token, 18, "#fbf4e0")
            ink = "#c9302c" if tile.number in (6, 8) else "#2b2f36"
            canvas.text(tile.number, token + (0, -3), 18, ink, bold=True, anchor="center")
            likelihood = 6 - abs(tile.number - 7) # how many of the 36 rolls give it
            for i in range(likelihood):
                canvas.circle(token + ((2 * i - likelihood + 1) * 2.2, 11), 1.5, ink)

    def drawHarbor(self, edge, harbor):
        canvas = self.board
        ends = [PLACE_POSITIONS[place] for place in edge]
        middle = (ends[0] + ends[1]) / 2
        inland = next(TILE_CENTERS[id] for id, places in enumerate(TILE_PLACES) if set(edge) <= set(places)) # it touches a single tile
        center = middle + (middle - inland).normalize() * 42
        for end in ends:
            canvas.line(end.lerp(center, 0.12), center, 5, "#8a6239")
        canvas.circle(center + (0, 2), 21, "#174c69")
        canvas.circle(center, 21, "#fbf4e0")
        if harbor == "3:1":
            canvas.text(harbor, center + (0, -1), 16, "#2b2f36", bold=True, anchor="center")
        else:
            canvas.icon(harbor, center + (0, -6), 23)
            canvas.text("2:1", center + (0, 12), 10, "#2b2f36", bold=True, anchor="center")

    def drawBuilding(self, place, highlighted):
        color = Color(PLAYER_COLORS[place.owner.id])
        points = [PLACE_POSITIONS[place.id] + point for point in (COLONY if place.level == 1 else CITY)]
        if highlighted:
            self.canvas.outline(points, 13, "white")
        self.canvas.outline(points, 6, OUTLINE)
        self.canvas.polygon(points, color)
        self.canvas.polygon(points[1:4], color.lerp("black", 0.3)) # the roof

    def drawTitle(self, game, step):
        """What is happening, on the top left of the board"""
        canvas = self.canvas
        if game.winner:
            canvas.text(f"Player {game.winner.id} wins!", (24, 32), 24, bold=True)
        else:
            canvas.text(f"Turn {game.turn + 1}", (24, 32), 24, bold=True)
        if step:
            canvas.circle((31, 63), 6, PLAYER_COLORS[step.playerId])
            canvas.text(f"Player {step.playerId} {describe(step)}", (44, 62), 15)

    def drawControls(self, recording, position, playing, speed, hovered):
        canvas = self.canvas
        canvas.rect(CONTROLS, PANEL, 0)
        for name, rect in BUTTONS.items():
            canvas.rect(rect, Color(BUTTON).lerp("white", 0.15 if rect.collidepoint(hovered) else 0))
        for name, text in (("speed", f"{speed} moves/s"), ("new", "New game"), ("retry", "Play again from here")):
            canvas.text(text, BUTTONS[name].center, 13, anchor="center")
        x, y = BUTTONS["first"].center
        canvas.line((x - 6, y - 7), (x - 6, y + 7), 2.5, TEXT)
        canvas.polygon([(x - 3, y), (x + 8, y - 8), (x + 8, y + 8)], TEXT)
        x, y = BUTTONS["previous"].center
        canvas.polygon([(x - 7, y), (x + 5, y - 8), (x + 5, y + 8)], TEXT)
        x, y = BUTTONS["play"].center
        if playing:
            for side in (-5, 5):
                canvas.line((x + side, y - 6), (x + side, y + 6), 5, TEXT)
        else:
            canvas.polygon([(x + 9, y), (x - 6, y - 10), (x - 6, y + 10)], TEXT)
        x, y = BUTTONS["next"].center
        canvas.polygon([(x + 7, y), (x - 5, y - 8), (x - 5, y + 8)], TEXT)
        self.drawChart(recording, position)

    def drawChart(self, recording, position):
        """The points of the players during the game: it is also the timeline"""
        canvas = self.canvas
        steps = recording.steps
        for points in (0, 5, 10, POINTS_TO_WIN):
            y = CHART.bottom - CHART.height * points / POINTS_TO_WIN
            canvas.line((CHART.x, y), (CHART.right, y), 1, BUTTON)
            canvas.text(points, (CHART.x - 8, y - 1), 11, MUTED, anchor="midright")
        if not steps:
            return
        now = CHART.x + CHART.width * position / len(steps)
        for id, color in list(PLAYER_COLORS.items())[:len(recording.strategies)]:
            line = []
            for x in range(CHART.x, CHART.right + 1):
                step = steps[round((x - CHART.x) / CHART.width * (len(steps) - 1))]
                line.append((x, CHART.bottom - CHART.height * min(step.points[id - 1] / POINTS_TO_WIN, 1)))
            done = max(int(now) - CHART.x + 1, 2)
            for part, partColor in ((line, Color(color).lerp(PANEL, 0.65)), (line[:done], color)): # what is yet to come is darker
                pygame.draw.lines(canvas.surface, partColor, False, [Vector2(point) * SHARPNESS for point in part], 2 * SHARPNESS)
        canvas.line((now, CHART.y - 8), (now, CHART.bottom + 4), 1.5, MUTED)
        canvas.circle((now, CHART.y - 10), 6, TEXT)

    def drawPlayer(self, game, player, strategy):
        canvas = self.canvas
        color = PLAYER_COLORS[player.id]
        box = Rect(SIDEBAR.x + 12, 8 + (player.id - 1) * 140, SIDEBAR.width - 24, 132)
        if player is game.player: # who has to choose
            canvas.rect(box.inflate(4, 4), color, 10)
        canvas.rect(box, PANEL, 8)
        canvas.circle((box.x + 22, box.y + 24), 7, color)
        width = canvas.text(f"Player {player.id}", (box.x + 38, box.y + 23), 16, bold=True)
        canvas.text(strategy.name, (box.x + 46 + width, box.y + 24), 13, MUTED)
        width = canvas.text(f"/ {POINTS_TO_WIN}", (box.right - 14, box.y + 26), 13, MUTED, anchor="midright")
        canvas.text(player.points, (box.right - 20 - width, box.y + 23), 26, bold=True, anchor="midright")
        for i, resource in enumerate(RESOURCES):
            x, amount = box.x + 26 + 64 * i, player.resources[resource]
            canvas.icon(resource, (x, box.y + 61), 24)
            canvas.text(amount, (x + 18, box.y + 60), 16, TEXT if amount else MUTED, bold=bool(amount))
        x = box.x + 14
        for text, awarded in ((f"Street {player.longestStreet()}", game.longestStreetOwner is player), (f"Army {player.usedKnights}", game.largestArmyOwner is player)):
            width = font(12, awarded).size(text)[0] / SHARPNESS + 16
            canvas.rect((x, box.y + 82, width, 20), "#d9a520" if awarded else BUTTON, 10) # golden if it is worth two points
            canvas.text(text, (x + 8, box.y + 91), 12, "#1b1f26" if awarded else TEXT, bold=awarded)
            x += width + 6
        canvas.text(describeCards(player), (box.x + 14, box.y + 113), 12, MUTED)

    def drawMoves(self, recording, position, hovered):
        for number, rect in self.rows(recording, position):
            step = recording.steps[number - 1]
            if number == position or rect.collidepoint(hovered):
                self.canvas.rect(rect, BUTTON if number == position else PANEL, 5)
            color = TEXT if number <= position else MUTED
            if step.move == Move.PassTurn: # it is only the beginning of the following turn
                self.canvas.text(f"Turn {step.turn + 1}", (rect.x + 10, rect.centery - 1), 12, MUTED, bold=True)
                self.canvas.line((rect.x + 80, rect.centery), (rect.right - 10, rect.centery), 1, BUTTON)
            else:
                self.canvas.circle((rect.x + 16, rect.centery), 5, PLAYER_COLORS[step.playerId])
                self.canvas.text(describe(step), (rect.x + 30, rect.centery - 1), 14, color)
