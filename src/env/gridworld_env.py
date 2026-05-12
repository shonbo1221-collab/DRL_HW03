import random
from dataclasses import dataclass

import numpy as np


@dataclass
class GridObject:
    name: str
    position: tuple[int, int]


class GridWorldEnv:
    ACTIONS = {
        0: (-1, 0),
        1: (1, 0),
        2: (0, -1),
        3: (0, 1),
    }
    ACTION_NAMES = ["up", "down", "left", "right"]

    def __init__(self, mode="static", grid_size=4, max_steps=40, seed=None):
        if mode not in {"static", "player", "random"}:
            raise ValueError("mode must be one of: static, player, random")
        self.mode = mode
        self.grid_size = grid_size
        self.max_steps = max_steps
        self.rng = random.Random(seed)
        self.action_space_n = 4
        self.state_shape = (grid_size, grid_size, 4)
        self.state_dim = int(np.prod(self.state_shape))
        self.step_count = 0
        self.player = None
        self.goal = None
        self.pit = None
        self.wall = None

    def reset(self):
        self.step_count = 0
        fixed_goal = (0, 0)
        fixed_pit = (0, 1)
        fixed_wall = (1, 1)

        if self.mode == "static":
            self.player = GridObject("player", (0, 3))
            self.goal = GridObject("goal", fixed_goal)
            self.pit = GridObject("pit", fixed_pit)
            self.wall = GridObject("wall", fixed_wall)
        elif self.mode == "player":
            occupied = {fixed_goal, fixed_pit, fixed_wall}
            self.player = GridObject("player", self._sample_empty(occupied))
            self.goal = GridObject("goal", fixed_goal)
            self.pit = GridObject("pit", fixed_pit)
            self.wall = GridObject("wall", fixed_wall)
        else:
            positions = self._sample_unique_positions(4)
            self.player = GridObject("player", positions[0])
            self.goal = GridObject("goal", positions[1])
            self.pit = GridObject("pit", positions[2])
            self.wall = GridObject("wall", positions[3])
        return self._get_state()

    def step(self, action):
        if action not in self.ACTIONS:
            raise ValueError("action must be 0, 1, 2, or 3")

        self.step_count += 1
        dr, dc = self.ACTIONS[action]
        row, col = self.player.position
        next_pos = self._clip_position((row + dr, col + dc))

        reward = -0.1
        done = False
        info = {"action_name": self.ACTION_NAMES[action], "success": False, "failure": False, "hit_wall": False, "timeout": False}

        if next_pos == self.wall.position:
            reward = -1.0
            next_pos = self.player.position
            info["hit_wall"] = True
        else:
            self.player.position = next_pos

        if self.player.position == self.goal.position:
            reward = 10.0
            done = True
            info["success"] = True
        elif self.player.position == self.pit.position:
            reward = -10.0
            done = True
            info["failure"] = True
        elif self.step_count >= self.max_steps:
            reward = -1.0
            done = True
            info["timeout"] = True

        return self._get_state(), reward, done, info

    def get_positions(self):
        return {
            "player": self.player.position,
            "goal": self.goal.position,
            "pit": self.pit.position,
            "wall": self.wall.position,
        }

    def render_ascii(self):
        grid = [["." for _ in range(self.grid_size)] for _ in range(self.grid_size)]
        for symbol, obj in [("G", self.goal), ("P", self.pit), ("W", self.wall), ("A", self.player)]:
            r, c = obj.position
            grid[r][c] = symbol
        return "\n".join(" ".join(row) for row in grid)

    def _get_state(self):
        grid = np.zeros(self.state_shape, dtype=np.float32)
        for channel, obj in enumerate([self.player, self.goal, self.pit, self.wall]):
            r, c = obj.position
            grid[r, c, channel] = 1.0
        return grid.flatten()

    def _clip_position(self, position):
        row, col = position
        return min(max(row, 0), self.grid_size - 1), min(max(col, 0), self.grid_size - 1)

    def _sample_empty(self, occupied):
        candidates = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size) if (r, c) not in occupied]
        return self.rng.choice(candidates)

    def _sample_unique_positions(self, count):
        all_positions = [(r, c) for r in range(self.grid_size) for c in range(self.grid_size)]
        return self.rng.sample(all_positions, count)
