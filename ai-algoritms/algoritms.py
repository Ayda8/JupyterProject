import pygame
import heapq
from enum import Enum
from dataclasses import dataclass
from typing import List, Tuple, Optional, Set
import random
import math

WINDOW_WIDTH = 1100
WINDOW_HEIGHT = 770
GRID_SIZE = 40
CELL_SIZE = WINDOW_HEIGHT // GRID_SIZE

WHITE = (255, 255, 255)
BLUE_LIGHT = (173, 216, 230)
BLUE = (100, 149, 237)
BLUE_DARK = (25, 25, 112)
PINK = (255, 182, 193)
PINK_DARK = (255, 105, 180)
RED = (239, 68, 68)
RED_DARK = (185, 28, 28)
SKY_BLUE = (135, 206, 250)
YELLOW = (250, 204, 21)
GREEN = (34, 197, 94)
LIME = (163, 230, 53)
GRAY = (107, 114, 128)
DARK_BG = (17, 24, 39)
LIGHT_GRAY = (229, 231, 235)
BLACK = (40, 40, 40)
ORANGE = (255, 165, 0)
PURPLE = (147, 51, 234)
OCEAN_BLUE = (0, 105, 148)
OCEAN_LIGHT = (64, 164, 223)
OCEAN_DARK = (0, 68, 102)
WAVE_FOAM = (240, 248, 255)


class CellType(Enum):
    EMPTY = 0
    WALL = 1
    START = 2
    END = 3
    VISITED = 4
    PATH = 5
    CURRENT = 6
    WAYPOINT = 7


@dataclass
class Node:
    row: int
    col: int
    type: CellType = CellType.EMPTY
    g_cost: float = float('inf')
    h_cost: float = 0
    parent: Optional['Node'] = None

    @property
    def f_cost(self):
        return self.g_cost + self.h_cost

    def __lt__(self, other):
        return self.f_cost < other.f_cost

    def __eq__(self, other):
        return self.row == other.row and self.col == other.col

    def __hash__(self):
        return hash((self.row, self.col))


class Grid:
    def __init__(self, rows: int, cols: int):
        self.rows = rows
        self.cols = cols
        self.grid: List[List[Node]] = []
        self.start: Optional[Node] = None
        self.end: Optional[Node] = None
        self.waypoints: List[Node] = []
        self.initialize()

    def initialize(self):
        """Initialize empty grid"""
        self.grid = []
        for row in range(self.rows):
            current_row = []
            for col in range(self.cols):
                node = Node(row, col)
                current_row.append(node)
            self.grid.append(current_row)

        start_row, start_col = 0, 0
        end_row, end_col = self.rows - 1, self.cols - 1

        self.start = self.grid[start_row][start_col]
        self.start.type = CellType.START

        self.end = self.grid[end_row][end_col]
        self.end.type = CellType.END

        waypoint1 = self.grid[self.rows // 3][self.cols // 2]
        waypoint1.type = CellType.WAYPOINT
        self.waypoints.append(waypoint1)

        waypoint2 = self.grid[2 * self.rows // 3][self.cols // 2]
        waypoint2.type = CellType.WAYPOINT
        self.waypoints.append(waypoint2)

    def get_node(self, row: int, col: int) -> Optional[Node]:
        """Get node at position"""
        if 0 <= row < self.rows and 0 <= col < self.cols:
            return self.grid[row][col]
        return None

    def get_neighbors(self, node: Node) -> List[Node]:
        """Get valid neighbors of a node"""
        neighbors = []
        directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

        for dr, dc in directions:
            new_row, new_col = node.row + dr, node.col + dc
            neighbor = self.get_node(new_row, new_col)
            if neighbor and neighbor.type != CellType.WALL:
                neighbors.append(neighbor)

        return neighbors

    def reset_path(self):
        """Clear visited and path nodes"""
        for row in self.grid:
            for node in row:
                if node.type in [CellType.VISITED, CellType.PATH, CellType.CURRENT]:
                    node.type = CellType.EMPTY
                node.g_cost = float('inf')
                node.h_cost = 0
                node.parent = None
        for waypoint in self.waypoints:
            waypoint.type = CellType.WAYPOINT

    def clear_all(self):
        """Clear everything except start, end, and waypoints"""
        for row in self.grid:
            for node in row:
                if node.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                    node.type = CellType.EMPTY
                node.g_cost = float('inf')
                node.h_cost = 0
                node.parent = None

    def generate_maze(self):
        """Generate random maze"""
        self.clear_all()
        for row in self.grid:
            for node in row:
                if node.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                    if random.random() < 0.3:
                        node.type = CellType.WALL


class PathfindingAlgorithm:
    """Base class for pathfinding algorithms"""

    @staticmethod
    def heuristic(node1: Node, node2: Node) -> float:
        """Manhattan distance heuristic"""
        return abs(node1.row - node2.row) + abs(node1.col - node2.col)

    @staticmethod
    def reconstruct_path(end_node: Node) -> List[Node]:
        """Reconstruct path from end to start"""
        path = []
        current = end_node
        while current.parent:
            path.append(current)
            current = current.parent
        path.reverse()
        return path


class AStarAlgorithm(PathfindingAlgorithm):
    """A* pathfinding algorithm"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        start.g_cost = 0
        start.h_cost = self.heuristic(start, end)

        open_set = [start]
        closed_set: Set[Node] = set()
        visited_order = []

        while open_set:
            current = heapq.heappop(open_set)

            if current in closed_set:
                continue

            closed_set.add(current)
            if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                current.type = CellType.VISITED
            visited_order.append(current)

            yield ('visiting', current)

            if current == end:
                path = self.reconstruct_path(end)
                yield ('complete', visited_order, path)
                return

            for neighbor in grid.get_neighbors(current):
                if neighbor in closed_set:
                    continue

                tentative_g = current.g_cost + 1

                if tentative_g < neighbor.g_cost:
                    neighbor.g_cost = tentative_g
                    neighbor.h_cost = self.heuristic(neighbor, end)
                    neighbor.parent = current

                    if neighbor not in open_set:
                        heapq.heappush(open_set, neighbor)

        yield ('complete', visited_order, [])


class DijkstraAlgorithm(PathfindingAlgorithm):
    """Dijkstra's pathfinding algorithm"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        start.g_cost = 0

        open_set = [start]
        closed_set: Set[Node] = set()
        visited_order = []

        while open_set:
            open_set.sort(key=lambda n: n.g_cost)
            current = open_set.pop(0)

            if current in closed_set:
                continue

            closed_set.add(current)
            if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                current.type = CellType.VISITED
            visited_order.append(current)

            yield ('visiting', current)

            if current == end:
                path = self.reconstruct_path(end)
                yield ('complete', visited_order, path)
                return

            for neighbor in grid.get_neighbors(current):
                if neighbor in closed_set:
                    continue

                tentative_g = current.g_cost + 1

                if tentative_g < neighbor.g_cost:
                    neighbor.g_cost = tentative_g
                    neighbor.parent = current

                    if neighbor not in open_set:
                        open_set.append(neighbor)

        yield ('complete', visited_order, [])


class BFSAlgorithm(PathfindingAlgorithm):
    """Breadth-First Search algorithm"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        queue = [start]
        visited: Set[Node] = {start}
        visited_order = []

        while queue:
            current = queue.pop(0)

            if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                current.type = CellType.VISITED
            visited_order.append(current)

            yield ('visiting', current)

            if current == end:
                path = self.reconstruct_path(end)
                yield ('complete', visited_order, path)
                return

            for neighbor in grid.get_neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    neighbor.parent = current
                    queue.append(neighbor)

        yield ('complete', visited_order, [])


class DFSAlgorithm(PathfindingAlgorithm):
    """Depth-First Search algorithm"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        stack = [start]
        visited: Set[Node] = set()
        visited_order = []

        while stack:
            current = stack.pop()

            if current in visited:
                continue

            visited.add(current)
            if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                current.type = CellType.VISITED
            visited_order.append(current)

            yield ('visiting', current)

            if current == end:
                path = self.reconstruct_path(end)
                yield ('complete', visited_order, path)
                return

            for neighbor in grid.get_neighbors(current):
                if neighbor not in visited:
                    neighbor.parent = current
                    stack.append(neighbor)

        yield ('complete', visited_order, [])


class GreedyBestFirstAlgorithm(PathfindingAlgorithm):
    """Greedy Best-First Search algorithm"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        start.h_cost = self.heuristic(start, end)

        open_set = [start]
        closed_set: Set[Node] = set()
        visited_order = []

        while open_set:
            open_set.sort(key=lambda n: n.h_cost)
            current = open_set.pop(0)

            if current in closed_set:
                continue

            closed_set.add(current)
            if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                current.type = CellType.VISITED
            visited_order.append(current)

            yield ('visiting', current)

            if current == end:
                path = self.reconstruct_path(end)
                yield ('complete', visited_order, path)
                return

            for neighbor in grid.get_neighbors(current):
                if neighbor in closed_set:
                    continue

                neighbor.h_cost = self.heuristic(neighbor, end)
                neighbor.parent = current

                if neighbor not in open_set:
                    open_set.append(neighbor)

        yield ('complete', visited_order, [])


class BidirectionalSearchAlgorithm(PathfindingAlgorithm):
    """Bidirectional Search"""

    def find_path(self, grid: Grid):
        start = grid.start
        end = grid.end

        forward_queue = [start]
        forward_visited = {start}
        forward_parent = {start: None}

        backward_queue = [end]
        backward_visited = {end}
        backward_parent = {end: None}

        visited_order = []

        while forward_queue and backward_queue:
            if forward_queue:
                current = forward_queue.pop(0)

                if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                    current.type = CellType.VISITED
                visited_order.append(current)

                yield ('visiting', current)

                if current in backward_visited:
                    path = self._reconstruct_bidirectional_path(
                        current, forward_parent, backward_parent
                    )
                    yield ('complete', visited_order, path)
                    return

                for neighbor in grid.get_neighbors(current):
                    if neighbor not in forward_visited:
                        forward_visited.add(neighbor)
                        forward_parent[neighbor] = current
                        forward_queue.append(neighbor)

            if backward_queue:
                current = backward_queue.pop(0)

                if current.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                    current.type = CellType.VISITED
                visited_order.append(current)

                yield ('visiting', current)

                if current in forward_visited:
                    path = self._reconstruct_bidirectional_path(
                        current, forward_parent, backward_parent
                    )
                    yield ('complete', visited_order, path)
                    return

                for neighbor in grid.get_neighbors(current):
                    if neighbor not in backward_visited:
                        backward_visited.add(neighbor)
                        backward_parent[neighbor] = current
                        backward_queue.append(neighbor)

        yield ('complete', visited_order, [])

    def _reconstruct_bidirectional_path(self, meeting_point, forward_parent, backward_parent):
        """Reconstruct path from bidirectional search"""
        path = []

        current = meeting_point
        forward_path = []
        while current is not None:
            forward_path.append(current)
            current = forward_parent.get(current)
        forward_path.reverse()

        current = backward_parent.get(meeting_point)
        backward_path = []
        while current is not None:
            backward_path.append(current)
            current = backward_parent.get(current)

        path = forward_path + backward_path
        return path


class SnakeInBoat:
    """Snake in a boat that moves along the path"""

    def __init__(self, cell_size: int):
        self.cell_size = cell_size
        self.current_pos = None
        self.target_pos = None
        self.path = []
        self.path_index = 0
        self.animation_progress = 0
        self.animation_speed = 0.1
        self.is_animating = False
        self.direction = 0  # angle in degrees
        self.wave_offset = 0  # for bobbing animation

    def start_animation(self, path: List[Node], start_node: Node):
        """Start snake boat animation along path"""
        if not path:
            return

        self.path = [start_node] + path
        self.path_index = 0
        self.animation_progress = 0
        self.is_animating = True
        self.wave_offset = 0

        if self.path:
            node = self.path[0]
            self.current_pos = (node.col * self.cell_size, node.row * self.cell_size)
            if len(self.path) > 1:
                next_node = self.path[1]
                self.target_pos = (next_node.col * self.cell_size, next_node.row * self.cell_size)
                self._update_direction()

    def _update_direction(self):
        """Update direction based on movement"""
        if self.current_pos and self.target_pos:
            dx = self.target_pos[0] - self.current_pos[0]
            dy = self.target_pos[1] - self.current_pos[1]
            self.direction = math.degrees(math.atan2(dy, dx))

    def update(self):
        """Update snake boat position"""
        if not self.is_animating or not self.path:
            return

        self.animation_progress += self.animation_speed
        self.wave_offset += 0.2  # Wave bobbing effect

        if self.animation_progress >= 1.0:
            self.animation_progress = 0
            self.path_index += 1

            if self.path_index >= len(self.path):
                self.is_animating = False
                return

            node = self.path[self.path_index]
            self.current_pos = (node.col * self.cell_size, node.row * self.cell_size)

            if self.path_index + 1 < len(self.path):
                next_node = self.path[self.path_index + 1]
                self.target_pos = (next_node.col * self.cell_size, next_node.row * self.cell_size)
                self._update_direction()
            else:
                self.is_animating = False

    def get_position(self):
        """Get interpolated position with wave bobbing"""
        if not self.current_pos or not self.target_pos:
            return self.current_pos

        x = self.current_pos[0] + (self.target_pos[0] - self.current_pos[0]) * self.animation_progress
        y = self.current_pos[1] + (self.target_pos[1] - self.current_pos[1]) * self.animation_progress

        # Add wave bobbing
        bob = math.sin(self.wave_offset) * 3

        return (x, y + bob)

    def draw(self, surface: pygame.Surface):
        """Draw snake in a boat on water"""
        if not self.is_animating or not self.current_pos:
            return

        pos = self.get_position()
        center_x = pos[0] + self.cell_size // 2
        center_y = pos[1] + self.cell_size // 2

        boat_width = self.cell_size * 1.5
        boat_height = self.cell_size * 0.7

        # Create rotated boat
        boat_surface = pygame.Surface((int(boat_width * 2), int(boat_height * 2)), pygame.SRCALPHA)
        boat_center = (int(boat_width), int(boat_height))

        # Boat body (brown wooden boat)
        boat_points = [
            (boat_center[0] - boat_width // 2, boat_center[1]),
            (boat_center[0] - boat_width // 3, boat_center[1] + boat_height // 2),
            (boat_center[0] + boat_width // 3, boat_center[1] + boat_height // 2),
            (boat_center[0] + boat_width // 2, boat_center[1])
        ]
        pygame.draw.polygon(boat_surface, (139, 90, 43), boat_points)
        pygame.draw.polygon(boat_surface, (101, 67, 33), boat_points, 3)

        # Boat interior (darker)
        interior_points = [
            (boat_center[0] - boat_width // 3, boat_center[1] + boat_height // 8),
            (boat_center[0] - boat_width // 4, boat_center[1] + boat_height // 3),
            (boat_center[0] + boat_width // 4, boat_center[1] + boat_height // 3),
            (boat_center[0] + boat_width // 3, boat_center[1] + boat_height // 8)
        ]
        pygame.draw.polygon(boat_surface, (101, 67, 33), interior_points)

        # Snake in boat (green)
        snake_x = boat_center[0]
        snake_y = boat_center[1] + boat_height // 8

        # Snake body coiled in boat
        body_segments = 4
        for i in range(body_segments):
            angle = (self.wave_offset + i) * 0.5
            segment_x = snake_x + math.cos(angle) * boat_height * 0.15
            segment_y = snake_y + math.sin(angle) * boat_height * 0.1
            size = int(boat_height * 0.25 - i * 0.03)
            pygame.draw.circle(boat_surface, LIME, (int(segment_x), int(segment_y)), size)

        # Snake head (looking forward)
        head_x = snake_x + boat_width // 6
        head_y = snake_y - boat_height // 8
        pygame.draw.circle(boat_surface, GREEN, (int(head_x), int(head_y)), int(boat_height * 0.25))

        # Snake eyes (white with black pupils)
        eye_size = int(boat_height * 0.08)
        left_eye = (int(head_x - eye_size), int(head_y - eye_size))
        right_eye = (int(head_x + eye_size), int(head_y - eye_size))
        pygame.draw.circle(boat_surface, WHITE, left_eye, eye_size)
        pygame.draw.circle(boat_surface, WHITE, right_eye, eye_size)
        pygame.draw.circle(boat_surface, BLACK, left_eye, eye_size // 2)
        pygame.draw.circle(boat_surface, BLACK, right_eye, eye_size // 2)

        # Snake tongue
        tongue_length = int(boat_height * 0.3)
        tongue_tip = (int(head_x + tongue_length), int(head_y))
        pygame.draw.line(boat_surface, RED_DARK, (int(head_x), int(head_y)), tongue_tip, 2)

        # Captain hat on snake
        hat_center = (int(head_x), int(head_y - boat_height * 0.2))
        pygame.draw.circle(boat_surface, WHITE, hat_center, int(boat_height * 0.15))
        hat_brim = pygame.Rect(hat_center[0] - boat_height * 0.2, hat_center[1],
                               int(boat_height * 0.4), int(boat_height * 0.1))
        pygame.draw.rect(boat_surface, WHITE, hat_brim, border_radius=3)

        # Oars on sides
        oar_length = boat_height * 0.6
        left_oar_end = (boat_center[0] - boat_width // 2 - oar_length // 2, boat_center[1])
        pygame.draw.line(boat_surface, (101, 67, 33),
                         (boat_center[0] - boat_width // 3, boat_center[1]), left_oar_end, 4)
        pygame.draw.circle(boat_surface, (139, 90, 43), left_oar_end, int(boat_height * 0.15))

        right_oar_end = (boat_center[0] + boat_width // 2 + oar_length // 2, boat_center[1])
        pygame.draw.line(boat_surface, (101, 67, 33),
                         (boat_center[0] + boat_width // 3, boat_center[1]), right_oar_end, 4)
        pygame.draw.circle(boat_surface, (139, 90, 43), right_oar_end, int(boat_height * 0.15))

        # Rotate the boat surface
        rotated_boat = pygame.transform.rotate(boat_surface, -self.direction)
        rotated_rect = rotated_boat.get_rect(center=(center_x, center_y))

        surface.blit(rotated_boat, rotated_rect)


class Visualizer:
    """Main visualizer class"""

    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
        pygame.display.set_caption("🐍🚗 Snake Car Pathfinding")
        self.clock = pygame.time.Clock()

        self.grid = Grid(GRID_SIZE, GRID_SIZE)
        self.algorithms = {
            'A*': AStarAlgorithm(),
            'Dijkstra': DijkstraAlgorithm(),
            'BFS': BFSAlgorithm(),
            'DFS': DFSAlgorithm(),
            'Greedy': GreedyBestFirstAlgorithm(),
            'Bidirectional': BidirectionalSearchAlgorithm()
        }
        self.current_algorithm = 'A*'
        self.algorithm_generator = None

        self.is_running = False
        self.is_drawing = False
        self.speed = 50

        self.stats = {
            'visited': 0,
            'path_length': 0,
            'algorithm': self.current_algorithm
        }

        self.snake_car = SnakeInBoat(CELL_SIZE)

        # Environment mode: 'city', 'jungle', or 'ocean'
        self.environment = 'ocean'

        self.font = pygame.font.Font(None, 32)
        self.small_font = pygame.font.Font(None, 24)

    def get_cell_color(self, cell_type: CellType) -> Tuple[int, int, int]:
        """Get color for cell type based on environment"""
        if self.environment == 'city':
            color_map = {
                CellType.EMPTY: SKY_BLUE,
                CellType.WALL: PINK,
                CellType.START: GREEN,
                CellType.END: RED,
                CellType.VISITED: BLUE_LIGHT,
                CellType.PATH: (80, 80, 80),
                CellType.CURRENT: BLUE,
                CellType.WAYPOINT: ORANGE
            }
        elif self.environment == 'ocean':
            color_map = {
                CellType.EMPTY: OCEAN_BLUE,
                CellType.WALL: (139, 69, 19),  # Brown rocks
                CellType.START: GREEN,
                CellType.END: RED,
                CellType.VISITED: OCEAN_LIGHT,
                CellType.PATH: (64, 164, 223),  # Water path
                CellType.CURRENT: BLUE,
                CellType.WAYPOINT: ORANGE
            }
        else:  # jungle
            color_map = {
                CellType.EMPTY: (34, 139, 34),
                CellType.WALL: (0, 100, 0),
                CellType.START: GREEN,
                CellType.END: RED,
                CellType.VISITED: (144, 238, 144),
                CellType.PATH: (139, 90, 43),
                CellType.CURRENT: BLUE,
                CellType.WAYPOINT: ORANGE
            }
        return color_map.get(cell_type, SKY_BLUE)

    def draw_grid(self):
        """Draw the grid with environment"""
        grid_width = self.grid.cols * CELL_SIZE
        grid_height = self.grid.rows * CELL_SIZE

        # Background based on environment
        if self.environment == 'ocean':
            pygame.draw.rect(self.screen, OCEAN_DARK, (0, 0, grid_width, grid_height))
        else:
            pygame.draw.rect(self.screen, SKY_BLUE, (0, 0, grid_width, grid_height))

        for row in range(self.grid.rows):
            for col in range(self.grid.cols):
                node = self.grid.grid[row][col]
                x = col * CELL_SIZE
                y = row * CELL_SIZE

                if self.environment == 'city':
                    self.draw_city_cell(node, x, y)
                elif self.environment == 'ocean':
                    self.draw_ocean_cell(node, x, y, row, col)
                else:  # jungle
                    self.draw_jungle_cell(node, x, y)

                # Light grid lines
                pygame.draw.rect(self.screen, (200, 200, 200, 50), (x, y, CELL_SIZE, CELL_SIZE), 1)

    def draw_ocean_cell(self, node, x, y, row, col):
        """Draw ocean-themed cell"""
        if node.type == CellType.PATH:
            # Water path - lighter blue with animated waves
            base_color = OCEAN_LIGHT
            wave_offset = (row + col + pygame.time.get_ticks() // 100) % 3
            if wave_offset == 0:
                base_color = (74, 174, 233)
            elif wave_offset == 1:
                base_color = (54, 154, 213)
            pygame.draw.rect(self.screen, base_color, (x, y, CELL_SIZE, CELL_SIZE))

            # Wave foam
            if random.random() > 0.7:
                foam_x = x + random.randint(0, CELL_SIZE)
                foam_y = y + random.randint(0, CELL_SIZE)
                pygame.draw.circle(self.screen, WAVE_FOAM, (foam_x, foam_y), 2)

        elif node.type == CellType.WALL:
            # Rocks/coral
            pygame.draw.rect(self.screen, (139, 69, 19), (x, y, CELL_SIZE, CELL_SIZE))
            # Add coral effect
            coral_center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, (255, 127, 80), coral_center, CELL_SIZE // 4)
            pygame.draw.circle(self.screen, (255, 99, 71), coral_center, CELL_SIZE // 6)

        elif node.type == CellType.EMPTY:
            # Deep ocean water with animated waves
            base_color = OCEAN_BLUE
            wave_offset = (row + col + pygame.time.get_ticks() // 150) % 2
            if wave_offset == 0:
                base_color = OCEAN_DARK
            pygame.draw.rect(self.screen, base_color, (x, y, CELL_SIZE, CELL_SIZE))

            # Occasional bubbles
            if random.random() > 0.95:
                bubble_x = x + random.randint(CELL_SIZE // 4, 3 * CELL_SIZE // 4)
                bubble_y = y + random.randint(CELL_SIZE // 4, 3 * CELL_SIZE // 4)
                pygame.draw.circle(self.screen, WAVE_FOAM, (bubble_x, bubble_y), 2)

        elif node.type == CellType.VISITED:
            # Light ocean water
            pygame.draw.rect(self.screen, OCEAN_LIGHT, (x, y, CELL_SIZE, CELL_SIZE))

        elif node.type == CellType.START:
            # Starting buoy
            pygame.draw.rect(self.screen, OCEAN_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            buoy_center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, RED, buoy_center, CELL_SIZE // 3)
            pygame.draw.circle(self.screen, WHITE, buoy_center, CELL_SIZE // 4)
            # Buoy flag
            flag_points = [
                (x + CELL_SIZE // 2, y + CELL_SIZE // 6),
                (x + 3 * CELL_SIZE // 4, y + CELL_SIZE // 4),
                (x + CELL_SIZE // 2, y + CELL_SIZE // 3)
            ]
            pygame.draw.polygon(self.screen, GREEN, flag_points)

        elif node.type == CellType.END:
            # Ending buoy
            pygame.draw.rect(self.screen, OCEAN_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            buoy_center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, RED, buoy_center, CELL_SIZE // 3)
            pygame.draw.circle(self.screen, WHITE, buoy_center, CELL_SIZE // 4)
            # Checkered flag
            for i in range(2):
                for j in range(2):
                    check_color = RED if (i + j) % 2 == 0 else WHITE
                    check_rect = pygame.Rect(
                        x + CELL_SIZE // 2 + i * CELL_SIZE // 8 - CELL_SIZE // 8,
                        y + CELL_SIZE // 6 + j * CELL_SIZE // 8,
                        CELL_SIZE // 8, CELL_SIZE // 8
                    )
                    pygame.draw.rect(self.screen, check_color, check_rect)

        elif node.type == CellType.WAYPOINT:
            # Waypoint buoy
            pygame.draw.rect(self.screen, OCEAN_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            buoy_center = (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            pygame.draw.circle(self.screen, ORANGE, buoy_center, CELL_SIZE // 3)
            pygame.draw.circle(self.screen, WHITE, buoy_center, CELL_SIZE // 5)
        """Draw city-themed cell"""
        if node.type == CellType.PATH:
            # Road - dark gray with yellow lines
            pygame.draw.rect(self.screen, (80, 80, 80), (x, y, CELL_SIZE, CELL_SIZE))

            # Yellow center line (dashed)
            if (x // CELL_SIZE) % 2 == 0:
                line_start = (x + CELL_SIZE // 2, y)
                line_end = (x + CELL_SIZE // 2, y + CELL_SIZE)
                pygame.draw.line(self.screen, YELLOW, line_start, line_end, 2)

        elif node.type == CellType.WALL:
            # Pink buildings with windows
            pygame.draw.rect(self.screen, PINK, (x, y, CELL_SIZE, CELL_SIZE))
            pygame.draw.rect(self.screen, PINK_DARK, (x, y, CELL_SIZE, CELL_SIZE), 2)

            # Building windows (random pattern)
            window_size = CELL_SIZE // 6
            for i in range(2):
                for j in range(2):
                    if random.random() > 0.3:
                        window_x = x + window_size + i * window_size * 2
                        window_y = y + window_size + j * window_size * 2
                        pygame.draw.rect(self.screen, WINDOW_YELLOW,
                                         (window_x, window_y, window_size, window_size))

        elif node.type == CellType.EMPTY:
            # Blue sky background
            pygame.draw.rect(self.screen, SKY_BLUE, (x, y, CELL_SIZE, CELL_SIZE))

        elif node.type == CellType.VISITED:
            # Light blue visited area
            pygame.draw.rect(self.screen, BLUE_LIGHT, (x, y, CELL_SIZE, CELL_SIZE))

        elif node.type == CellType.START:
            # Starting point - green flag
            pygame.draw.rect(self.screen, SKY_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            flag_pole = (x + CELL_SIZE // 2, y + CELL_SIZE // 4)
            pygame.draw.line(self.screen, (101, 67, 33), flag_pole,
                             (x + CELL_SIZE // 2, y + 3 * CELL_SIZE // 4), 3)
            flag_points = [
                (x + CELL_SIZE // 2, y + CELL_SIZE // 4),
                (x + 3 * CELL_SIZE // 4, y + CELL_SIZE // 3),
                (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            ]
            pygame.draw.polygon(self.screen, GREEN, flag_points)

        elif node.type == CellType.END:
            # Ending point - checkered flag
            pygame.draw.rect(self.screen, SKY_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            flag_pole = (x + CELL_SIZE // 2, y + CELL_SIZE // 4)
            pygame.draw.line(self.screen, (101, 67, 33), flag_pole,
                             (x + CELL_SIZE // 2, y + 3 * CELL_SIZE // 4), 3)
            for i in range(2):
                for j in range(2):
                    check_color = RED if (i + j) % 2 == 0 else WHITE
                    check_rect = pygame.Rect(
                        x + CELL_SIZE // 2 + i * CELL_SIZE // 8,
                        y + CELL_SIZE // 4 + j * CELL_SIZE // 8,
                        CELL_SIZE // 8, CELL_SIZE // 8
                    )
                    pygame.draw.rect(self.screen, check_color, check_rect)

        elif node.type == CellType.WAYPOINT:
            # Waypoint - orange sign
            pygame.draw.rect(self.screen, SKY_BLUE, (x, y, CELL_SIZE, CELL_SIZE))
            sign_rect = pygame.Rect(x + CELL_SIZE // 4, y + CELL_SIZE // 4,
                                    CELL_SIZE // 2, CELL_SIZE // 2)
            pygame.draw.rect(self.screen, ORANGE, sign_rect, border_radius=4)
            pygame.draw.rect(self.screen, BLACK, sign_rect, 2, border_radius=4)

    def draw_jungle_cell(self, node, x, y):
        """Draw jungle-themed cell"""
        if node.type == CellType.PATH:
            # Dirt path - brown
            pygame.draw.rect(self.screen, (139, 90, 43), (x, y, CELL_SIZE, CELL_SIZE))
            # Add some texture
            for _ in range(3):
                dot_x = x + random.randint(0, CELL_SIZE)
                dot_y = y + random.randint(0, CELL_SIZE)
                pygame.draw.circle(self.screen, (160, 110, 60), (dot_x, dot_y), 1)

        elif node.type == CellType.WALL:
            # Jungle trees - dark green with lighter foliage
            pygame.draw.rect(self.screen, (101, 67, 33), (x + CELL_SIZE // 3, y + CELL_SIZE // 3,
                                                          CELL_SIZE // 3, CELL_SIZE // 2))
            # Tree top - circles of leaves
            tree_center = (x + CELL_SIZE // 2, y + CELL_SIZE // 3)
            pygame.draw.circle(self.screen, (0, 100, 0), tree_center, CELL_SIZE // 3)
            pygame.draw.circle(self.screen, (34, 139, 34), tree_center, CELL_SIZE // 4)

        elif node.type == CellType.EMPTY:
            # Grass
            pygame.draw.rect(self.screen, (34, 139, 34), (x, y, CELL_SIZE, CELL_SIZE))
            if (x // CELL_SIZE + y // CELL_SIZE) % 2 == 0:
                pygame.draw.rect(self.screen, (50, 205, 50), (x, y, CELL_SIZE, CELL_SIZE))

        elif node.type == CellType.VISITED:
            # Light grass
            pygame.draw.rect(self.screen, (144, 238, 144), (x, y, CELL_SIZE, CELL_SIZE))

        elif node.type == CellType.START:
            # Starting flag in jungle
            pygame.draw.rect(self.screen, (34, 139, 34), (x, y, CELL_SIZE, CELL_SIZE))
            flag_pole = (x + CELL_SIZE // 2, y + CELL_SIZE // 4)
            pygame.draw.line(self.screen, (101, 67, 33), flag_pole,
                             (x + CELL_SIZE // 2, y + 3 * CELL_SIZE // 4), 3)
            flag_points = [
                (x + CELL_SIZE // 2, y + CELL_SIZE // 4),
                (x + 3 * CELL_SIZE // 4, y + CELL_SIZE // 3),
                (x + CELL_SIZE // 2, y + CELL_SIZE // 2)
            ]
            pygame.draw.polygon(self.screen, GREEN, flag_points)

        elif node.type == CellType.END:
            # Ending flag in jungle
            pygame.draw.rect(self.screen, (34, 139, 34), (x, y, CELL_SIZE, CELL_SIZE))
            flag_pole = (x + CELL_SIZE // 2, y + CELL_SIZE // 4)
            pygame.draw.line(self.screen, (101, 67, 33), flag_pole,
                             (x + CELL_SIZE // 2, y + 3 * CELL_SIZE // 4), 3)
            for i in range(2):
                for j in range(2):
                    check_color = RED if (i + j) % 2 == 0 else WHITE
                    check_rect = pygame.Rect(
                        x + CELL_SIZE // 2 + i * CELL_SIZE // 8,
                        y + CELL_SIZE // 4 + j * CELL_SIZE // 8,
                        CELL_SIZE // 8, CELL_SIZE // 8
                    )
                    pygame.draw.rect(self.screen, check_color, check_rect)

        elif node.type == CellType.WAYPOINT:
            # Waypoint in jungle
            pygame.draw.rect(self.screen, (34, 139, 34), (x, y, CELL_SIZE, CELL_SIZE))
            sign_rect = pygame.Rect(x + CELL_SIZE // 4, y + CELL_SIZE // 4,
                                    CELL_SIZE // 2, CELL_SIZE // 2)
            pygame.draw.rect(self.screen, ORANGE, sign_rect, border_radius=4)
            pygame.draw.rect(self.screen, BLACK, sign_rect, 2, border_radius=4)

    def draw_ui(self):
        """Draw UI elements"""
        ui_x = self.grid.cols * CELL_SIZE
        pygame.draw.rect(self.screen, DARK_BG, (ui_x, 0, WINDOW_WIDTH - ui_x, WINDOW_HEIGHT))

        y_offset = 20

        title = self.font.render("Snake Car", True, GREEN)
        self.screen.blit(title, (ui_x + 20, y_offset))
        y_offset += 35
        subtitle = self.small_font.render("Pathfinding", True, WHITE)
        self.screen.blit(subtitle, (ui_x + 20, y_offset))
        y_offset += 40

        algo_text = self.small_font.render("Algorithm:", True, WHITE)
        self.screen.blit(algo_text, (ui_x + 20, y_offset))
        y_offset += 30

        for i, algo_name in enumerate(self.algorithms.keys()):
            color = YELLOW if algo_name == self.current_algorithm else GRAY
            algo_btn = self.small_font.render(f"[{algo_name}]", True, color)
            self.screen.blit(algo_btn, (ui_x + 20, y_offset + i * 25))

        y_offset += 180

        stats_title = self.small_font.render("Statistics:", True, WHITE)
        self.screen.blit(stats_title, (ui_x + 20, y_offset))
        y_offset += 30

        visited_text = self.small_font.render(f"Visited: {self.stats['visited']}", True, BLUE_LIGHT)
        self.screen.blit(visited_text, (ui_x + 20, y_offset))
        y_offset += 30

        path_text = self.small_font.render(f"Path: {self.stats['path_length']}", True, YELLOW)
        self.screen.blit(path_text, (ui_x + 20, y_offset))
        y_offset += 50

        instructions = [
            "Controls:",
            "SPACE - Start",
            "ESC - Stop & Restart",
            "C - Clear Path",
            "M - Generate Maze",
            "E - Toggle City/Jungle",
            "1-6 - Algorithm",
            "",
            "Left Click - Walls",
            "Shift+Click - Start",
            "Ctrl+Click - End"
        ]

        # Show environment
        env_text = self.small_font.render(f"Environment: {self.environment.upper()}", True, YELLOW)
        self.screen.blit(env_text, (ui_x + 20, y_offset))
        y_offset += 30

        if self.is_running:
            status_text = self.small_font.render("STATUS: Running...", True, (0, 255, 0))
            self.screen.blit(status_text, (ui_x + 20, y_offset))
            y_offset += 30
        elif self.snake_car.is_animating:
            status_text = self.small_font.render("STATUS: Driving...", True, GREEN)
            self.screen.blit(status_text, (ui_x + 20, y_offset))
            y_offset += 30

        for instruction in instructions:
            text = self.small_font.render(instruction, True, WHITE)
            self.screen.blit(text, (ui_x + 20, y_offset))
            y_offset += 25

    def handle_mouse_click(self, pos: Tuple[int, int], button: int, shift_pressed: bool = False,
                           ctrl_pressed: bool = False):
        """Handle mouse click on grid"""
        if self.is_running:
            return

        x, y = pos
        col = x // CELL_SIZE
        row = y // CELL_SIZE

        if col >= self.grid.cols or row >= self.grid.rows:
            return

        node = self.grid.get_node(row, col)
        if not node:
            return

        if button == 1 and shift_pressed:
            if node.type not in [CellType.END, CellType.WAYPOINT]:
                if self.grid.start:
                    self.grid.start.type = CellType.EMPTY
                node.type = CellType.START
                self.grid.start = node

        elif button == 1 and ctrl_pressed:
            if node.type not in [CellType.START, CellType.WAYPOINT]:
                if self.grid.end:
                    self.grid.end.type = CellType.EMPTY
                node.type = CellType.END
                self.grid.end = node

        elif button == 1:
            if node.type not in [CellType.START, CellType.END, CellType.WAYPOINT]:
                node.type = CellType.WALL if node.type != CellType.WALL else CellType.EMPTY

    def stop_algorithm(self):
        """Stop and restart"""
        self.is_running = False
        self.algorithm_generator = None
        self.snake_car.is_animating = False
        self.grid.clear_all()
        self.grid.initialize()
        self.stats['visited'] = 0
        self.stats['path_length'] = 0
        self.current_algorithm = 'A*'

    def start_algorithm(self):
        """Start the selected algorithm"""
        if self.is_running or self.snake_car.is_animating:
            return

        self.grid.reset_path()
        self.stats['visited'] = 0
        self.stats['path_length'] = 0
        self.stats['algorithm'] = self.current_algorithm

        all_waypoints = [self.grid.start] + self.grid.waypoints + [self.grid.end]
        complete_path = []

        for i in range(len(all_waypoints) - 1):
            start_point = all_waypoints[i]
            end_point = all_waypoints[i + 1]

            self.grid.start = start_point
            self.grid.end = end_point

            for row in self.grid.grid:
                for node in row:
                    node.g_cost = float('inf')
                    node.h_cost = 0
                    node.parent = None

            algorithm = self.algorithms[self.current_algorithm]
            gen = algorithm.find_path(self.grid)

            segment_path = []
            for result in gen:
                if result[0] == 'complete':
                    segment_path = result[2]
                    break

            if i == 0:
                complete_path.append(start_point)

            if segment_path:
                complete_path.extend(segment_path)
            else:
                complete_path.append(end_point)

        self.grid.start = all_waypoints[0]
        self.grid.end = all_waypoints[-1]

        for node in complete_path:
            if node.type == CellType.EMPTY or node.type == CellType.VISITED:
                node.type = CellType.PATH

        for waypoint in all_waypoints:
            if waypoint == self.grid.start:
                waypoint.type = CellType.START
            elif waypoint == self.grid.end:
                waypoint.type = CellType.END
            elif waypoint in self.grid.waypoints:
                waypoint.type = CellType.WAYPOINT

        self.stats['path_length'] = len(complete_path)

        if complete_path:
            self.snake_car.start_animation(complete_path, all_waypoints[0])

    def run(self):
        """Main loop"""
        running = True

        while running:
            self.clock.tick(self.speed)

            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

                elif event.type == pygame.MOUSEBUTTONDOWN:
                    self.is_drawing = True
                    keys = pygame.key.get_mods()
                    shift_pressed = keys & pygame.KMOD_SHIFT
                    ctrl_pressed = keys & pygame.KMOD_CTRL
                    self.handle_mouse_click(event.pos, event.button, shift_pressed, ctrl_pressed)

                elif event.type == pygame.MOUSEBUTTONUP:
                    self.is_drawing = False

                elif event.type == pygame.MOUSEMOTION:
                    if self.is_drawing:
                        keys = pygame.key.get_mods()
                        shift_pressed = keys & pygame.KMOD_SHIFT
                        ctrl_pressed = keys & pygame.KMOD_CTRL
                        self.handle_mouse_click(event.pos, 1, shift_pressed, ctrl_pressed)

                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_SPACE:
                        self.start_algorithm()
                    elif event.key == pygame.K_ESCAPE:
                        self.stop_algorithm()
                    elif event.key == pygame.K_c:
                        if not self.is_running:
                            self.grid.reset_path()
                            self.stats['visited'] = 0
                            self.stats['path_length'] = 0
                            self.snake_car.is_animating = False
                    elif event.key == pygame.K_m:
                        if not self.is_running:
                            self.grid.generate_maze()
                    elif event.key == pygame.K_e:
                        # Toggle environment
                        if not self.is_running:
                            self.environment = 'jungle' if self.environment == 'city' else 'city'
                    elif event.key == pygame.K_1:
                        self.current_algorithm = 'A*'
                    elif event.key == pygame.K_2:
                        self.current_algorithm = 'Dijkstra'
                    elif event.key == pygame.K_3:
                        self.current_algorithm = 'BFS'
                    elif event.key == pygame.K_4:
                        self.current_algorithm = 'DFS'
                    elif event.key == pygame.K_5:
                        self.current_algorithm = 'Greedy'
                    elif event.key == pygame.K_6:
                        self.current_algorithm = 'Bidirectional'

            self.snake_car.update()

            self.screen.fill(SKY_BLUE)
            self.draw_grid()
            self.snake_car.draw(self.screen)
            self.draw_ui()
            pygame.display.flip()

        pygame.quit()


if __name__ == "__main__":
    visualizer = Visualizer()
    visualizer.run()