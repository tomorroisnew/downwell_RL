"""See what every game's model input looks like while training runs.

    python viewer.py      in a second terminal, next to train.py. Ctrl+C closes it, training is not affected

Each training game writes a small text picture of its latest observation to the views folder (ShareView),
this program puts them side by side.
"""
import glob
import os
import shutil
import sys
import time

import gymnasium as gym

from env import TERRAIN_CELLS, ENEMY_CELLS, ENEMY_KIND_OF_INDEX, PROJECTILE_CELL, PLAYER_CELL, ROWS_ABOVE, GRID_ROWS, GRID_COLS

VIEWS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "views")
EVERY = 0.2                       # seconds between pictures, more often can not be followed by eye anyway
WIDTH = GRID_COLS * 2 + 2         # characters of one picture
HORIZONTAL = ["   ", "<  ", "  >"]


class ShareView(gym.Wrapper):
    """Used by train.py: saves what the model sees of this game."""

    def __init__(self, env, rank):
        super().__init__(env)
        os.makedirs(VIEWS, exist_ok=True)
        self.rank = rank
        self.path = os.path.join(VIEWS, f"env_{rank:02d}.txt")
        self.total = 0.0
        self.last_write = 0.0

    def reset(self, **kwargs):
        self.total = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.total += reward
        if time.time() - self.last_write >= EVERY:
            self.last_write = time.time()
            try:
                self.write(observation, action, reward, info["level"])
            except OSError:
                pass   # the viewer is reading the file right now, the next picture will do
        return observation, reward, terminated, truncated, info

    def write(self, observation, action, reward, level):
        grid = observation["grid"]
        hp, ammo, gems = observation["stats"][:3]
        player_col = self.env.unwrapped.last_info.get("player_col")
        lines = [f"game {self.rank} lvl {level:.0f}  {HORIZONTAL[action[0]]} {'JUMP' if action[1] else ''}",
                 f"hp {hp:.0f} ammo {ammo:.0f} gem {gems:.0f}",
                 f"r {reward:+.3f} sum {self.total:+.3f}",
                 "+" + "-" * (GRID_COLS * 2) + "+"]
        for row in range(GRID_ROWS):
            cells = ""
            for col in range(GRID_COLS):
                if row == ROWS_ABOVE and col == player_col:
                    cells += PLAYER_CELL
                elif grid[2, row, col]:
                    cells += PROJECTILE_CELL
                elif grid[1, row, col]:
                    cells += ENEMY_CELLS[ENEMY_KIND_OF_INDEX[grid[1, row, col]]]
                else:
                    cells += TERRAIN_CELLS[grid[0, row, col]]
            lines.append("|" + cells + "|")
        lines.append("+" + "-" * (GRID_COLS * 2) + "+")
        with open(self.path + ".tmp", "w") as file:
            file.write("\n".join(lines))
        os.replace(self.path + ".tmp", self.path)   # the viewer never sees half a picture


def screen():
    """All the pictures next to each other, as many per row as the terminal is wide."""
    pictures = []
    for path in sorted(glob.glob(os.path.join(VIEWS, "env_*.txt"))):
        if time.time() - os.path.getmtime(path) > 60:
            continue                                  # left over from a run with more games
        try:
            with open(path) as file:
                pictures.append(file.read().split("\n"))
        except OSError:
            pass
    if not pictures:
        return ["Waiting for train.py..."]
    per_row = max(1, shutil.get_terminal_size().columns // (WIDTH + 2))
    lines = []
    for start in range(0, len(pictures), per_row):
        for parts in zip(*pictures[start:start + per_row]):
            lines.append("  ".join(part[:WIDTH].ljust(WIDTH) for part in parts))
    lines.append("P player  # solid  B breakable  = platform  ^ hazard  M gun  "
                 "E stompable  X unstompable  @ boss  * projectile")
    return lines


if __name__ == "__main__":
    os.system("")                                     # makes Windows terminals understand the cursor codes
    sys.stdout.write("\x1b[2J\x1b[?25l")              # clear the screen, hide the cursor
    try:
        while True:
            sys.stdout.write("\x1b[H" + "\x1b[K\n".join(screen()) + "\x1b[K\x1b[J")
            sys.stdout.flush()
            time.sleep(EVERY)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\x1b[?25h\n")               # show the cursor again
