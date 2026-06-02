import pygame
import heapq
from collections import deque

# ---------------- SETTINGS ----------------
TILE = 28
COLS = 20
ROWS = 22
WIDTH = COLS * TILE
HEIGHT = ROWS * TILE + 70
FPS = 60

# Colors
BLACK = (10, 10, 26)
WHITE = (255, 255, 255)
YELLOW = (255, 215, 0)
WALL_COLOR = (26, 26, 74)
PELLET_COLOR = (255, 217, 102)
RED = (255, 80, 80)
PINK = (255, 170, 255)
CYAN = (100, 220, 255)
ORANGE = (255, 180, 80)

# Maze: 1 = wall, 0 = pellet, 2 = empty
MAZE = [
    "11111111111111111111",
    "10000000000000000001",
    "10110110111101101101",
    "10000000000000000001",
    "10110101111110101101",
    "10000100000000100001",
    "11110111011101110111",
    "00000100000000100000",
    "11110101122211101111",
    "00000100022200100000",
    "11110101111101110111",
    "10000000000000000001",
    "10110110111101101101",
    "10010000000000000101",
    "11010110111101101011",
    "10000100000000100001",
    "10111101111101111101",
    "10000000000010000001",
    "10110110111101101101",
    "10000000000000000001",
    "10110111111111110101",
    "11111111111111111111",
]


# ---------------- PATHFINDING ALGORITHMS ----------------

def is_wall(grid, x, y):
    """Check if cell at (x, y) is a wall or out of bounds."""
    if x < 0 or x >= COLS or y < 0 or y >= ROWS:
        return True
    return grid[y][x] == 1


def get_neighbors(grid, x, y):
    """Return walkable neighbor cells (up, down, left, right)."""
    neighbors = []
    for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
        nx, ny = x + dx, y + dy
        if not is_wall(grid, nx, ny):
            neighbors.append((nx, ny))
    return neighbors


def astar(grid, start, goal):
    """
    A* search algorithm.
    f(n) = g(n) + h(n)
      g = steps from start
      h = Estimate distance to goal (heuristic)
    Returns list of (x, y) cells from start (exclusive) to goal.
    """
    if start == goal:
        return []

    open_list = []
    heapq.heappush(open_list, (0, start))
    came_from = {start: None}
    g_score = {start: 0}

    while open_list:
        _, current = heapq.heappop(open_list)

        if current == goal:
            # Reconstruct path
            path = []
            while current != start:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path

        for neighbor in get_neighbors(grid, current[0], current[1]):
            new_g = g_score[current] + 1
            if neighbor not in g_score or new_g < g_score[neighbor]:
                g_score[neighbor] = new_g
                h = abs(neighbor[0] - goal[0]) + abs(neighbor[1] - goal[1])
                f = new_g + h
                heapq.heappush(open_list, (f, neighbor))
                came_from[neighbor] = current

    return []


def bfs(grid, start, goal):
    """
    Breadth-First Search.
    Explores level by level. Guarantees shortest path on unweighted grids.
    """
    if start == goal:
        return []

    queue = deque([start])
    came_from = {start: None}

    while queue:
        current = queue.popleft()
        if current == goal:
            path = []
            while current != start:
                path.append(current)
                current = came_from[current]
            path.reverse()
            return path
        for neighbor in get_neighbors(grid, current[0], current[1]):
            if neighbor not in came_from:
                came_from[neighbor] = current
                queue.append(neighbor)
    return []


# ---------------- SCORE SAVING ----------------

def save_score(score):
    """Score ko text file mein likho."""
    with open("score.txt", "w") as f:
        f.write(str(score))


# ---------------- GHOST AI ----------------

def get_ghost_target(ghost, player, frame):
    """
    Decide where the ghost wants to go (its goal cell).
    Each ghost has a different strategy.
    """
    mode = ghost["mode"]

    if mode == "chase":
        # Blinky - go directly to player
        return (player["x"], player["y"])

    if mode == "ambush":
        # Pinky - go 4 tiles ahead of player (try to cut them off)
        tx = player["x"] + player["dir"][0] * 4
        ty = player["y"] + player["dir"][1] * 4
        tx = max(0, min(COLS - 1, tx))
        ty = max(0, min(ROWS - 1, ty))
        return (tx, ty)

    if mode == "flank":
        # Inky - approach from behind
        tx = player["x"] - player["dir"][0] * 3
        ty = player["y"] - player["dir"][1] * 3
        tx = max(0, min(COLS - 1, tx))
        ty = max(0, min(ROWS - 1, ty))
        return (tx, ty)

    if mode == "scatter":
        # Clyde - rotate between four corners
        corners = [(1, 1), (COLS - 2, 1), (1, ROWS - 2), (COLS - 2, ROWS - 2)]
        return corners[(frame // 120) % 4]

    return (player["x"], player["y"])


def update_ghost(ghost, grid, player, frame):
    """Calculate ghost's path and move one step along it."""
    target = get_ghost_target(ghost, player, frame)

    # If target is a wall, fall back to chasing the player
    if is_wall(grid, target[0], target[1]):
        target = (player["x"], player["y"])

    # Inky uses BFS, others use A*
    if ghost["mode"] == "flank":
        path = bfs(grid, (ghost["x"], ghost["y"]), target)
    else:
        path = astar(grid, (ghost["x"], ghost["y"]), target)

    ghost["path"] = path

    # Move one step along the path
    if path:
        next_x, next_y = path[0]
        ghost["dir"] = (next_x - ghost["x"], next_y - ghost["y"])
        ghost["x"] = next_x
        ghost["y"] = next_y


# ---------------- DRAWING ----------------

def draw_maze(screen, grid):
    """Draw walls and pellets."""
    for y in range(ROWS):
        for x in range(COLS):
            cell = grid[y][x]
            if cell == 1:
                rect = pygame.Rect(x * TILE, y * TILE, TILE, TILE)
                pygame.draw.rect(screen, WALL_COLOR, rect)
                pygame.draw.rect(screen, (56, 56, 168), rect, 1)
            elif cell == 0:
                cx = x * TILE + TILE // 2
                cy = y * TILE + TILE // 2
                pygame.draw.circle(screen, PELLET_COLOR, (cx, cy), 3)


def draw_player(screen, player):
    """Draw Pac-Man as a yellow circle."""
    cx = player["x"] * TILE + TILE // 2
    cy = player["y"] * TILE + TILE // 2
    pygame.draw.circle(screen, YELLOW, (cx, cy), TILE // 2 - 2)


def draw_ghost(screen, ghost):
    """Draw ghost as a colored circle with eyes."""
    cx = ghost["x"] * TILE + TILE // 2
    cy = ghost["y"] * TILE + TILE // 2
    pygame.draw.circle(screen, ghost["color"], (cx, cy), TILE // 2 - 3)
    # Eyes
    pygame.draw.circle(screen, WHITE, (cx - 5, cy - 3), 3)
    pygame.draw.circle(screen, WHITE, (cx + 5, cy - 3), 3)
    pygame.draw.circle(screen, BLACK, (cx - 5, cy - 3), 1)
    pygame.draw.circle(screen, BLACK, (cx + 5, cy - 3), 1)


def draw_path(screen, ghost):
    """Draw ghost's planned path as dashed line (for AI visualization)."""
    if not ghost["path"]:
        return
    points = [(ghost["x"] * TILE + TILE // 2, ghost["y"] * TILE + TILE // 2)]
    for px, py in ghost["path"]:
        points.append((px * TILE + TILE // 2, py * TILE + TILE // 2))
    for i in range(len(points) - 1):
        if i % 2 == 0:  # dashed effect
            pygame.draw.line(screen, ghost["color"], points[i], points[i + 1], 2)


def draw_hud(screen, font, score, lives, pellets, show_paths):
    """Draw score, lives, and help text below the maze."""
    y = ROWS * TILE + 10
    screen.blit(font.render(f"Score: {score}", True, WHITE), (10, y))
    screen.blit(font.render(f"Lives: {lives}", True, WHITE), (180, y))
    screen.blit(font.render(f"Pellets: {pellets}", True, WHITE), (320, y))
    paths_txt = "ON" if show_paths else "OFF"
    help_str = f"G: paths ({paths_txt})   R: reset   ESC: quit"
    screen.blit(font.render(help_str, True, (160, 160, 160)), (10, y + 28))


# ---------------- GAME SETUP ----------------
def create_grid():
    grid = []

    for row in MAZE:
        new_row = []

        for c in row:
            new_row.append(int(c))

        grid.append(new_row)

    return grid

def count_pellets(grid):
    """Count remaining pellets on the grid."""
    total = 0
    for row in grid:
        total += row.count(0)
    return total


def reset_game():
    """Set up a fresh game state."""
    grid = create_grid()
    player = {
        "x": 10, "y": 19,
        "dir": (0, 0),
        "next_dir": (0, 0),
    }
    ghosts = [
        {"x": 9,  "y": 8,  "color": RED,    "name": "Blinky", "mode": "chase",   "path": [], "dir": (0, -1)},
        {"x": 10, "y": 8,  "color": PINK,   "name": "Pinky",  "mode": "ambush",  "path": [], "dir": (0, -1)},
        {"x": 9,  "y": 9,  "color": CYAN,   "name": "Inky",   "mode": "flank",   "path": [], "dir": (0, -1)},
        {"x": 10, "y": 9,  "color": ORANGE, "name": "Clyde",  "mode": "scatter", "path": [], "dir": (0, -1)},
    ]
    return grid, player, ghosts


def move_player(player, grid):
    """Try to move player in queued direction, else continue in current direction."""
    # Try the queued (new) direction first
    nx = player["x"] + player["next_dir"][0]
    ny = player["y"] + player["next_dir"][1]
    if player["next_dir"] != (0, 0) and not is_wall(grid, nx, ny):
        player["dir"] = player["next_dir"]

    # Move in current direction
    tx = player["x"] + player["dir"][0]
    ty = player["y"] + player["dir"][1]
    if not is_wall(grid, tx, ty):
        player["x"] = tx
        player["y"] = ty


# ---------------- MAIN GAME LOOP ----------------

def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Pac-Man AI - A* Pathfinding")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("Consolas", 20, bold=True)
    big_font = pygame.font.SysFont("Consolas", 48, bold=True)

    grid, player, ghosts = reset_game()
    score = 0
    lives = 3
    pellets_left = count_pellets(grid)
    game_over = False
    won = False
    score_saved = False
    show_paths = True
    frame = 0

    PLAYER_SPEED = 8   # player moves every 8 frames
    GHOST_SPEED = 14   # ghosts move every 14 frames

    running = True
    while running:
        # ---- Handle input ----
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_r:
                    grid, player, ghosts = reset_game()
                    score = 0
                    lives = 3
                    pellets_left = count_pellets(grid)
                    game_over = False
                    won = False
                    score_saved = False
                    frame = 0
                elif event.key == pygame.K_g:
                    show_paths = not show_paths
                elif event.key in (pygame.K_UP, pygame.K_w):
                    player["next_dir"] = (0, -1)
                elif event.key in (pygame.K_DOWN, pygame.K_s):
                    player["next_dir"] = (0, 1)
                elif event.key in (pygame.K_LEFT, pygame.K_a):
                    player["next_dir"] = (-1, 0)
                elif event.key in (pygame.K_RIGHT, pygame.K_d):
                    player["next_dir"] = (1, 0)

        # ---- Update game ----
        if not game_over:
            frame += 1

            # Move player
            if frame % PLAYER_SPEED == 0:
                move_player(player, grid)
                # Eat pellet
                if grid[player["y"]][player["x"]] == 0:
                    grid[player["y"]][player["x"]] = 2
                    score += 10
                    pellets_left -= 1
                    if pellets_left == 0:
                        won = True
                        game_over = True

            # Move ghosts
            if frame % GHOST_SPEED == 0:
                for ghost in ghosts:
                    update_ghost(ghost, grid, player, frame)

            # Check collisions
            for ghost in ghosts:
                if ghost["x"] == player["x"] and ghost["y"] == player["y"]:
                    lives -= 1
                    if lives <= 0:
                        game_over = True
                    else:
                        # Respawn
                        player["x"], player["y"] = 10, 19
                        player["dir"] = (0, 0)
                        player["next_dir"] = (0, 0)
                        starts = [(9, 8), (10, 8), (9, 9), (10, 9)]
                        for g, pos in zip(ghosts, starts):
                            g["x"], g["y"] = pos
                            g["path"] = []
                    break

        # ---- Draw everything ----
        screen.fill(BLACK)
        draw_maze(screen, grid)

        if show_paths:
            for ghost in ghosts:
                draw_path(screen, ghost)

        for ghost in ghosts:
            draw_ghost(screen, ghost)
        draw_player(screen, player)
        draw_hud(screen, font, score, lives, pellets_left, show_paths)

        # Game over overlay
        if game_over:
            # Save score once when the game ends
            if not score_saved:
                save_score(score)
                score_saved = True

            overlay = pygame.Surface((WIDTH, ROWS * TILE))
            overlay.set_alpha(180)
            overlay.fill(BLACK)
            screen.blit(overlay, (0, 0))
            msg = "YOU WIN!" if won else "GAME OVER"
            color = (120, 255, 170) if won else (255, 120, 120)
            txt = big_font.render(msg, True, color)
            rect = txt.get_rect(center=(WIDTH // 2, (ROWS * TILE) // 2 - 20))
            screen.blit(txt, rect)
            sub = font.render(f"Score: {score}  -  Press R to restart", True, WHITE)
            srect = sub.get_rect(center=(WIDTH // 2, (ROWS * TILE) // 2 + 30))
            screen.blit(sub, srect)

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()