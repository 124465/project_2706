import heapq
import math

import numpy as np


def sanitize_cost_map(cost_map, obstacle_threshold=250):
    cost = np.asarray(cost_map, dtype=np.float32)
    blocked = cost >= float(obstacle_threshold)
    sanitized = cost.copy()
    sanitized[blocked] = np.inf
    return sanitized


def find_start_point(cost_map, obstacle_threshold=250):
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    center_x = width // 2
    search_rows = range(height - 1, max(height - 80, -1), -1)
    search_radius = max(10, width // 8)

    best_point = None
    best_score = None

    for y in search_rows:
        for dx in range(-search_radius, search_radius + 1):
            x = center_x + dx
            if x < 0 or x >= width:
                continue
            cell_cost = cost[y, x]
            if cell_cost >= obstacle_threshold:
                continue
            score = float(cell_cost) + abs(dx) * 0.5 + (height - 1 - y) * 0.1
            if best_score is None or score < best_score:
                best_score = score
                best_point = (x, y)

    if best_point is None:
        raise RuntimeError("Failed to find a valid start point from the bottom region")
    return best_point


def select_goal_point(cost_map, obstacle_threshold=250, top_band_ratio=0.35):
    cost = np.asarray(cost_map, dtype=np.float32)
    height, width = cost.shape
    top_limit = max(1, int(height * top_band_ratio))
    center_x = width / 2.0

    best_point = None
    best_score = None

    for y in range(top_limit):
        row = cost[y]
        valid_x = np.where(row < obstacle_threshold)[0]
        if len(valid_x) == 0:
            continue
        for x in valid_x:
            goal_bias = (top_limit - y) * 0.8
            lateral_penalty = abs(x - center_x) / max(width, 1)
            score = float(cost[y, x]) - goal_bias + lateral_penalty
            if best_score is None or score < best_score:
                best_score = score
                best_point = (int(x), int(y))

    if best_point is None:
        raise RuntimeError("Failed to find a valid goal point from the top band")
    return best_point


def heuristic(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def get_neighbors(x, y, width, height):
    for dx, dy, step_cost in (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ):
        nx = x + dx
        ny = y + dy
        if 0 <= nx < width and 0 <= ny < height:
            yield nx, ny, step_cost


def reconstruct_path(came_from, current):
    path = [current]
    while current in came_from:
        current = came_from[current]
        path.append(current)
    path.reverse()
    return path


def astar_path(cost_map, start, goal, obstacle_threshold=250):
    cost = sanitize_cost_map(cost_map, obstacle_threshold=obstacle_threshold)
    height, width = cost.shape
    sx, sy = start
    gx, gy = goal

    if not (0 <= sx < width and 0 <= sy < height):
        raise ValueError("Start point is out of bounds")
    if not (0 <= gx < width and 0 <= gy < height):
        raise ValueError("Goal point is out of bounds")
    if not np.isfinite(cost[sy, sx]):
        raise ValueError("Start point is blocked")
    if not np.isfinite(cost[gy, gx]):
        raise ValueError("Goal point is blocked")

    frontier = []
    heapq.heappush(frontier, (0.0, start))
    came_from = {}
    g_score = {start: 0.0}

    while frontier:
        _, current = heapq.heappop(frontier)
        if current == goal:
            return reconstruct_path(came_from, current)

        cx, cy = current
        for nx, ny, step_weight in get_neighbors(cx, cy, width, height):
            cell_cost = cost[ny, nx]
            if not np.isfinite(cell_cost):
                continue

            move_cost = step_weight * (1.0 + float(cell_cost) / 50.0)
            tentative = g_score[current] + move_cost
            neighbor = (nx, ny)

            if tentative < g_score.get(neighbor, float("inf")):
                came_from[neighbor] = current
                g_score[neighbor] = tentative
                priority = tentative + heuristic(neighbor, goal)
                heapq.heappush(frontier, (priority, neighbor))

    raise RuntimeError("Failed to plan a path with A* on the provided cost map")


def simplify_path(path, min_distance=8.0):
    if len(path) <= 2:
        return path

    simplified = [path[0]]
    last_point = path[0]

    for point in path[1:-1]:
        if heuristic(point, last_point) >= min_distance:
            simplified.append(point)
            last_point = point

    if simplified[-1] != path[-1]:
        simplified.append(path[-1])
    return simplified


def compute_path_cost(cost_map, path):
    cost = np.asarray(cost_map, dtype=np.float32)
    total = 0.0
    for x, y in path:
        total += float(cost[y, x])
    return total


def plan_local_path(cost_map, start=None, goal=None, obstacle_threshold=250, simplify=True):
    start = start or find_start_point(cost_map, obstacle_threshold=obstacle_threshold)
    goal = goal or select_goal_point(cost_map, obstacle_threshold=obstacle_threshold)
    dense_path = astar_path(
        cost_map,
        start=start,
        goal=goal,
        obstacle_threshold=obstacle_threshold,
    )
    final_path = simplify_path(dense_path) if simplify else dense_path

    return {
        "start": [int(start[0]), int(start[1])],
        "goal": [int(goal[0]), int(goal[1])],
        "path_points": [[int(x), int(y)] for x, y in final_path],
        "dense_path_points": [[int(x), int(y)] for x, y in dense_path],
        "path_cost": compute_path_cost(cost_map, dense_path),
        "path_length": len(dense_path),
    }
