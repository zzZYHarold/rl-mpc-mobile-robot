"""Circular-obstacle world definitions and random map generation."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import json
from typing import Iterable

import numpy as np

WORLD_NAMES = ("simple", "random", "hard")


@dataclass(frozen=True)
class CircleObstacle:
    """A circular obstacle represented by its center and radius in metres."""

    x: float
    y: float
    radius: float

    @property
    def center(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    def as_tuple(self) -> tuple[float, float, float]:
        return self.x, self.y, self.radius

    def as_record(self) -> dict[str, float]:
        return {"x": float(self.x), "y": float(self.y), "radius": float(self.radius)}


@dataclass(frozen=True)
class WorldRecord:
    """Canonical geometry shared by the 2D and MuJoCo environments."""

    world: str
    world_seed: int | None
    map_size: float
    start: tuple[float, float, float]
    goal: tuple[float, float]
    obstacles: tuple[CircleObstacle, ...]
    map_hash: str

    @property
    def active_obstacle_count(self) -> int:
        return len(self.obstacles)

    def geometry_payload(self) -> dict[str, object]:
        return normalized_geometry_payload(
            map_size=self.map_size,
            start=self.start,
            goal=self.goal,
            obstacles=self.obstacles,
        )

    def as_record(self) -> dict[str, object]:
        return {
            "world": self.world,
            "world_seed": self.world_seed,
            **self.geometry_payload(),
            "active_obstacle_count": self.active_obstacle_count,
            "map_hash": self.map_hash,
        }


def normalized_geometry_payload(
    *,
    map_size: float,
    start: Iterable[float],
    goal: Iterable[float],
    obstacles: Iterable[CircleObstacle],
) -> dict[str, object]:
    """Return stable JSON-safe geometry for map identity and archives."""
    return {
        "map_size": float(map_size),
        "start": [float(value) for value in start],
        "goal": [float(value) for value in goal],
        "obstacles": [obstacle.as_record() for obstacle in obstacles],
    }


def canonical_map_json(payload: dict[str, object]) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def geometry_map_hash(payload: dict[str, object]) -> str:
    return hashlib.sha256(canonical_map_json(payload).encode("utf-8")).hexdigest()


def world_generation_config(config: dict, world: str) -> dict:
    if world not in WORLD_NAMES:
        raise ValueError(f"world must be one of {WORLD_NAMES}, got {world!r}")
    defaults = (
        {"num_obstacles": 4, "radius_range": [0.35, 0.65]}
        if world == "random"
        else {"num_obstacles": 7, "radius_range": [0.35, 0.60]}
    )
    legacy = config.get("random_world", {}) if world == "random" else {}
    return {**defaults, **legacy, **config.get("worlds", {}).get(world, {})}


def build_world_record(
    config: dict,
    world: str,
    *,
    rng: np.random.Generator,
    world_seed: int | None,
    start: Iterable[float] | None = None,
    goal: Iterable[float] | None = None,
    obstacles: Iterable[CircleObstacle] | None = None,
) -> WorldRecord:
    """Resolve one world without changing the established sampling sequence."""
    if world not in WORLD_NAMES:
        raise ValueError(f"world must be one of {WORLD_NAMES}, got {world!r}")
    start_array = np.asarray(
        list(start) if start is not None
        else config.get("start", [-3.0, -3.0, np.pi / 4.0]), dtype=float
    )
    goal_array = np.asarray(
        list(goal) if goal is not None else config.get("goal", [3.0, 3.0]), dtype=float
    )
    if start_array.size == 2:
        heading = float(np.arctan2(goal_array[1] - start_array[1], goal_array[0] - start_array[0]))
        start_array = np.array([start_array[0], start_array[1], heading], dtype=float)
    if start_array.size != 3 or goal_array.size != 2:
        raise ValueError("start must contain [x, y, theta] and goal must contain [x, y]")

    if obstacles is not None:
        selected = tuple(obstacles)
    elif world == "simple":
        selected = tuple(obstacles_from_config(config.get("obstacles", [])))
    else:
        world_config = world_generation_config(config, world)
        selected = tuple(generate_random_world(
            rng=rng,
            map_size=float(config.get("map_size", 8.0)),
            num_obstacles=int(world_config["num_obstacles"]),
            radius_range=tuple(float(v) for v in world_config["radius_range"]),
            start=(float(start_array[0]), float(start_array[1])),
            goal=(float(goal_array[0]), float(goal_array[1])),
            endpoint_clearance=float(world_config.get("endpoint_clearance", 0.75)),
            obstacle_clearance=float(world_config.get("obstacle_clearance", 0.15)),
            robot_radius=float(config.get("robot_radius", 0.18)),
            feasibility_clearance=float(world_config.get("feasibility_clearance", 0.05)),
            grid_resolution=float(world_config.get("grid_resolution", 0.10)),
            max_world_attempts=int(world_config.get("max_world_attempts", 200)),
        ))
    payload = normalized_geometry_payload(
        map_size=float(config.get("map_size", 8.0)), start=start_array,
        goal=goal_array, obstacles=selected,
    )
    return WorldRecord(
        world=world, world_seed=None if world_seed is None else int(world_seed),
        map_size=float(config.get("map_size", 8.0)),
        start=tuple(float(value) for value in start_array),
        goal=tuple(float(value) for value in goal_array),
        obstacles=selected, map_hash=geometry_map_hash(payload),
    )


def obstacles_from_config(items: Iterable[dict | Iterable[float]]) -> list[CircleObstacle]:
    """Convert YAML-friendly obstacle records into dataclass instances."""
    obstacles: list[CircleObstacle] = []
    for item in items:
        if isinstance(item, dict):
            obstacles.append(
                CircleObstacle(float(item["x"]), float(item["y"]), float(item["radius"]))
            )
        else:
            x, y, radius = item
            obstacles.append(CircleObstacle(float(x), float(y), float(radius)))
    return obstacles


def generate_random_world(
    rng: np.random.Generator,
    map_size: float = 8.0,
    num_obstacles: int = 4,
    radius_range: tuple[float, float] = (0.35, 0.65),
    start: tuple[float, float] = (-3.0, -3.0),
    goal: tuple[float, float] = (3.0, 3.0),
    endpoint_clearance: float = 0.75,
    obstacle_clearance: float = 0.15,
    max_attempts: int = 2000,
    robot_radius: float = 0.18,
    feasibility_clearance: float = 0.05,
    grid_resolution: float = 0.10,
    max_world_attempts: int = 200,
    require_feasible: bool = True,
) -> list[CircleObstacle]:
    """Sample non-overlapping obstacles and reject obviously sealed maps.

    Feasibility is checked on an inflated occupancy grid. It is a geometric
    sanity check rather than a planner: navigation remains the controller's job.
    """
    for _ in range(max_world_attempts):
        try:
            obstacles = _sample_non_overlapping_obstacles(
                rng=rng,
                map_size=map_size,
                num_obstacles=num_obstacles,
                radius_range=radius_range,
                start=start,
                goal=goal,
                endpoint_clearance=endpoint_clearance,
                obstacle_clearance=obstacle_clearance,
                max_attempts=max_attempts,
            )
        except RuntimeError:
            continue
        if not require_feasible or is_world_feasible(
            obstacles=obstacles,
            map_size=map_size,
            start=start,
            goal=goal,
            robot_radius=robot_radius,
            clearance=feasibility_clearance,
            grid_resolution=grid_resolution,
        ):
            return obstacles

    raise RuntimeError(
        "Could not generate a feasible random world; reduce obstacle density "
        "or increase max_world_attempts"
    )


def _sample_non_overlapping_obstacles(
    rng: np.random.Generator,
    map_size: float,
    num_obstacles: int,
    radius_range: tuple[float, float],
    start: tuple[float, float],
    goal: tuple[float, float],
    endpoint_clearance: float,
    obstacle_clearance: float,
    max_attempts: int,
) -> list[CircleObstacle]:
    """Place one candidate set of non-overlapping circular obstacles."""
    half = map_size / 2.0
    start_array = np.asarray(start, dtype=float)
    goal_array = np.asarray(goal, dtype=float)
    obstacles: list[CircleObstacle] = []

    for _ in range(max_attempts):
        if len(obstacles) >= num_obstacles:
            break
        radius = float(rng.uniform(*radius_range))
        margin = radius + 0.25
        center = rng.uniform(-half + margin, half - margin, size=2)

        if np.linalg.norm(center - start_array) < radius + endpoint_clearance:
            continue
        if np.linalg.norm(center - goal_array) < radius + endpoint_clearance:
            continue
        if any(
            np.linalg.norm(center - obstacle.center)
            < radius + obstacle.radius + obstacle_clearance
            for obstacle in obstacles
        ):
            continue
        obstacles.append(CircleObstacle(float(center[0]), float(center[1]), radius))

    if len(obstacles) != num_obstacles:
        raise RuntimeError("Could not place a non-overlapping obstacle set")
    return obstacles


def is_world_feasible(
    obstacles: Iterable[CircleObstacle],
    map_size: float,
    start: tuple[float, float],
    goal: tuple[float, float],
    robot_radius: float = 0.18,
    clearance: float = 0.05,
    grid_resolution: float = 0.10,
) -> bool:
    """Return whether an inflated four-connected grid joins start and goal."""
    if map_size <= 0.0 or grid_resolution <= 0.0:
        raise ValueError("map_size and grid_resolution must be positive")

    half = map_size / 2.0
    margin = robot_radius + clearance
    coordinates = np.arange(-half + margin, half - margin + 1e-9, grid_resolution)
    if coordinates.size == 0:
        return False

    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="xy")
    occupied = np.zeros(grid_x.shape, dtype=bool)
    for obstacle in obstacles:
        inflated_radius = obstacle.radius + margin
        occupied |= (grid_x - obstacle.x) ** 2 + (grid_y - obstacle.y) ** 2 <= (
            inflated_radius**2
        )

    def nearest_cell(point: tuple[float, float]) -> tuple[int, int]:
        column = int(np.argmin(np.abs(coordinates - point[0])))
        row = int(np.argmin(np.abs(coordinates - point[1])))
        return row, column

    start_cell = nearest_cell(start)
    goal_cell = nearest_cell(goal)
    if occupied[start_cell] or occupied[goal_cell]:
        return False

    queue: deque[tuple[int, int]] = deque([start_cell])
    visited = np.zeros_like(occupied)
    visited[start_cell] = True
    neighbours = ((-1, 0), (1, 0), (0, -1), (0, 1))

    while queue:
        row, column = queue.popleft()
        if (row, column) == goal_cell:
            return True
        for row_delta, column_delta in neighbours:
            next_row = row + row_delta
            next_column = column + column_delta
            if not (
                0 <= next_row < occupied.shape[0]
                and 0 <= next_column < occupied.shape[1]
            ):
                continue
            if occupied[next_row, next_column] or visited[next_row, next_column]:
                continue
            visited[next_row, next_column] = True
            queue.append((next_row, next_column))

    return False
