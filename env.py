import atexit
import os
import subprocess
import sys
import time
import numpy as np
import gymnasium as gym
from gymnasium.spaces import Box, MultiDiscrete, Dict
from WellHacker import WellHacker, UPGRADE_SLOTS, GUN_OFFSETS, HP, HP_MAX, DEATH, GEMS, LEVEL, PLAYER_Y, FRAME, DEBUG_MODE

# Id of objects, sorted by how they interact in game
SOLID = [55, 63, 62]
BREAKABLE = [56, 213, 249]
PLATFORM = [57, 64]
HAZARD = [61, 66, 255]
GUN_MODULE = [215, 250]   # pickup that changes your gun (triple shot). 250 is the red mound (gemChunk)
PROJECTILE = [69, 70, 71, 103, 226, 227]   # enemy bullets
ENEMY = [
    72, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93,
    95, 96, 97, 98, 99, 100, 101, 102, 104, 105, 106, 107, 108, 109, 110, 111, 112, 114,
    115, 116, 117, 118, 119, 120, 121, 123, 124, 125, 126, 127, 130, 131, 132, 133, 134,
    135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 149, 150, 151, 152,
    153, 154, 155, 156, 157, 158, 159, 160, 162, 163, 164, 165, 166, 167, 168, 169, 170,
    241
]

# Enemy kinds, the value in the enemy channel. Everything in ENEMY that is not listed here can be stomped.
# Not verified in game: the data.win has no code, so these come from the names, check them while playing
BOSS = [72, 73]   # FINALBOSS, bossTentacle
UNSTOMPABLE = [81, 91, 134, 140, 152, 156, 77, 164,   # the red ones (RedBall, RedJelly, Fishred, Firebat)
               75, 90, 142]                           # turtles (spiked shell) and Mine
ENEMY_KIND = {}
for type_id in ENEMY:       ENEMY_KIND[type_id] = 1   # stompable
for type_id in UNSTOMPABLE: ENEMY_KIND[type_id] = 2
for type_id in BOSS:        ENEMY_KIND[type_id] = 3

# What goes in the enemy channel is a number of its own for every enemy type (1, 2, 3 ... 0 = no enemy), so the model can
# find out how each one behaves. The number is only a name: extractor.py turns it into a learned description.
# The kinds above are only used for the symbols in the terminal.
ENEMY_IDS = sorted(set(ENEMY) | set(BOSS) | set(UNSTOMPABLE))
ENEMY_INDEX = {type_id: index + 1 for index, type_id in enumerate(ENEMY_IDS)}
ENEMY_KIND_OF_INDEX = [0] + [ENEMY_KIND[type_id] for type_id in ENEMY_IDS]

# One channel for all terrain, the value says what it is (0 = empty)
TERRAIN = {}
for type_id in SOLID:     TERRAIN[type_id] = 1
for type_id in BREAKABLE: TERRAIN[type_id] = 2
for type_id in PLATFORM:  TERRAIN[type_id] = 3
for type_id in HAZARD:    TERRAIN[type_id] = 4
for type_id in GUN_MODULE: TERRAIN[type_id] = 5

# Upgrade names from language.ini. The upgrades vector is indexed backwards: slot = 20 - id
# (Candle id 7 -> slot 13, Laser Sight id 12 -> slot 8, Knife and Fork id 11 -> slot 9, Popping Gems id 16 -> slot 4).
# Timeout sat in slot 5 and not slot 3, so ids 15 and 17 are swapped here compared to language.ini. Apple id 13 -> slot 7 did NOT show up
UPGRADE_NAMES = {0: "Blast Module", 1: "Reverse Engineering", 3: "Rest In Pieces", 4: "Gem Powered",
                 5: "Gunpowder Blocks", 6: "Youth", 7: "Candle", 8: "Hot Casing", 9: "Drone", 10: "Gem Attractor",
                 11: "Knife And Fork", 12: "Laser Sight", 13: "Apple", 14: "Member's Card", 15: "Timeout",
                 16: "Popping Gems", 17: "Heart Balloon", 18: "Rocket Jump", 20: "Gem Sick"}

# Starting the game
GAME_DIR = os.environ.get("DOWNWELL_DIR", r"C:\GOG Games\Downwell")   # where the game is installed
GAME_EXE = os.path.join(GAME_DIR, "Downwell.exe")
SAVE_SUBDIR = "Downwell_DRMfree_20161119"   # GameMaker keeps the save in %LOCALAPPDATA%\<this>\save.ini
# A fresh save with the sound off
DEFAULT_SAVE = """[option]
hardMode="-1.000000"
masterGain="0.000000"
fullscreenreset="-1.000000"
fullscreenSet="-1.000000"
"""

# Rewards. Measured with a random shooting agent: one level is about 3500-4000 px, so about 230 tiles = 23 reward
# from depth, and a level gives 40-100 gems. Depth is the main signal, the rest is sized against it:
DEPTH_REWARD = 0.1       # per Y_STEP of new depth, about 23 per level
Y_STEP = 16              # one tile
NEW_LEVEL_REWARD = 15.0  # once, when the level number goes up, so finishing a level is worth ~40% of its depth
GEM_REWARD = 0.15        # per gem, 100 gems is 5, so gems matter but do not beat going down
HIT_PENALTY = -1.0       # per hit taken, the same as 10 tiles of depth
DEATH_PENALTY = -5.0     # dying ends the episode and throws away all the depth that was still to come
TIME_PENALTY = -0.002    # every step, so waiting around is not free. A whole level time limit of it is -4.8, kept small
                         # on purpose: if living costs too much, the best move becomes dying quickly
LEVEL_TIME_LIMIT = 2 * 60 * 60   # game frames (2 minutes at 60 fps) to finish a level, or the episode is cut off
MENU_TRIES = 30         # how many times to press jump on a menu (the upgrade choice) before giving up
SCAN_AFTER = 10         # tries without finding the player before the slow memory scan is used (see get_level_observation)
GAME_SPEED = 600      # frames per second the game is run at (60 in the game, in practice about 45). The game logic counts
                      # frames, not seconds, so this only makes the same frames come faster. 1 = as fast as the game can
NORMAL_SPEED = 60     # the speed used while resetting, so the start of an episode is always the same frame
FRAME_SKIP = 3        # game frames per step. The game is frozen in between and then runs exactly this many frames

# Actions: two groups of keys that can be held at the same time. The keys are held until the action changes
#   horizontal: 0 nothing, 1 left, 2 right
#   jump:       0 nothing, 1 space (jump on the ground, shoot in the air)
KEY_LEFT, KEY_RIGHT, KEY_SPACE = 0x25, 0x27, 0x20
HORIZONTAL_KEYS = [None, KEY_LEFT, KEY_RIGHT]

TILE = 16
PLAYER_X_RANGE = (-500, 1500)     # where the player can really be (the well is 160 ... 320, side rooms are further out)
PLAYER_Y_RANGE = (-500, 50000)    # a level is about 5000 pixels deep
ROWS_ABOVE, ROWS_BELOW = 4, 10
GRID_ROWS = ROWS_ABOVE + 1 + ROWS_BELOW   # 4 above + the player's row + 10 below = 15
GRID_COLS = 11                            # the well is 11 tile centres wide (x = 160 ... 320)
CAMERA_ID, PLAYER_ID = 22, 0

# How a cell looks in the terminal. Each cell is 2 characters wide (symbol + space) so the grid looks square.
EMPTY_CELL      = ". "
TERRAIN_CELLS = [
    EMPTY_CELL,                                   # 0 empty
    "# ",                                         # 1 solid
    "B ",                                         # 2 breakable
    "= ",                                         # 3 platform
    "^ ",                                         # 4 hazard
    "M ",                                         # 5 gun module
]
ENEMY_CELLS     = [None, "E ", "X ", "@ "]   # 1 stompable, 2 unstompable, 3 boss
PROJECTILE_CELL = "* "
PLAYER_CELL     = "P "

class DownwellEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 20}

    def __init__(self, render_mode=None, rank=0, root="downwell_instances"):
        super().__init__()
        self.render_mode = render_mode
        self.action_space = MultiDiscrete([3, 2])   # [horizontal, jump/shoot]
        self.observation_space = Dict({
            # terrain 0-5, enemy 0-len(ENEMY_IDS) (its own number), projectile 0/1. Not 255 as the highest value, or
            # stable-baselines would take the grid for a picture and divide it by 255
            'grid': Box(low=0, high=max(5, len(ENEMY_IDS)), shape=(3, GRID_ROWS, GRID_COLS), dtype=np.uint8),
            'stats': Box(low=-np.inf, high=np.inf, shape=(5,), dtype=np.float32),   # hp, ammo, gems, player x, player y
            'upgrades': Box(low=0, high=1, shape=(UPGRADE_SLOTS,), dtype=np.float32),   # 1 = equipped
            'gun': Box(low=-np.inf, high=np.inf, shape=(len(GUN_OFFSETS),), dtype=np.float32),   # fingerprint of the gun module
        })

        self.process = None
        self.process = self.launch_game(rank, root)
        self.reader = WellHacker(self.process.pid)
        self.reader.set_speed(GAME_SPEED)
        atexit.register(self.close)               # do not leave the game running if python stops
        self.head = None    # the first object of the instance list, found in reset() because it changes every level
        self.stats = None   # address of the ammo slot, the other stats are relative to it
        self.last_stats = {}
        self.held = set()   # keys that are currently down
        self.previous = None   # hp, gems, level, y of the last step, for the rewards
        self.max_y = 0
        self.menu_presses = 0
        self.rank = rank
        self.notes = 0      # lines written by note()
        self.last_full_observation = None

        # What render() draws: the last grid, some numbers about it, and the last error if there was one
        self.last_observation = None
        self.last_info = {}
        self.last_error = None
        self._screen_ready = False
        self._last_frame = None

    def launch_game(self, rank, root):
        """Start the game with its own save folder (LOCALAPPDATA points to it), so your real save is never touched
        and several games can run at the same time. Waits until the window and the game variables exist."""
        folder = os.path.abspath(os.path.join(root, f"env_{rank:02d}"))
        os.makedirs(os.path.join(folder, SAVE_SUBDIR), exist_ok=True)
        with open(os.path.join(folder, SAVE_SUBDIR, "save.ini"), "w") as save:
            save.write(DEFAULT_SAVE)

        process = subprocess.Popen([GAME_EXE], cwd=GAME_DIR, env=dict(os.environ, LOCALAPPDATA=folder),
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
        reader = None
        start = time.time()
        while time.time() - start < 30:
            if process.poll() is not None:
                raise RuntimeError("Downwell closed while starting")
            try:
                reader = reader or WellHacker(process.pid)
                reader._window()                                  # the window exists
                if reader.read_global(HP_MAX) is not None:        # and so do the game variables
                    time.sleep(1.0)                               # let the first room settle
                    return process
            except Exception:
                time.sleep(0.2)
        process.terminate()
        raise RuntimeError("Downwell did not start in 30 seconds")

    def grid_cell(self, object, left, player_row):
        """Pixel position -> (row, col) in the grid, or None if it is outside the grid."""
        row = int((object['y_pos'] + 8) // TILE) - player_row + ROWS_ABOVE
        col = int((object['x_pos'] - left) // TILE)
        if 0 <= row < GRID_ROWS and 0 <= col < GRID_COLS:
            return row, col
        return None

    def get_grid(self):
        objects = self.reader.get_objects(self.head)

        # First pass: find the camera and the player, the grid is positioned from them
        camera = player = None
        for object in objects:
            if object['type_id'] == CAMERA_ID: # Camera object
                camera = object

            if object['type_id'] == PLAYER_ID: # Player
                player = object

        if camera is None or player is None:
            self.last_observation = None
            return None # Not in a level (menu, loading)

        left = camera['x_pos'] - 88                       # left edge of the grid in pixels
        player_row = int((player['y_pos'] + 8) // TILE)   # tile row the player is on

        # Kept for render()
        self.last_info = {
            'player_x': player['x_pos'], 'player_y': player['y_pos'],
            'camera_x': camera['x_pos'], 'camera_y': camera['y_pos'],
            'player_col': int((player['x_pos'] - left) // TILE),   # the player is always on row ROWS_ABOVE
            'objects': len(objects),
        }

        # Separate objects by channel. 4 rows above the player, the player's row, 10 below, 11 columns wide
        terrain_channel = [[0] * GRID_COLS for _ in range(GRID_ROWS)]
        enemy_channel = [[0] * GRID_COLS for _ in range(GRID_ROWS)]
        projectile_channel = [[0] * GRID_COLS for _ in range(GRID_ROWS)]

        # Second pass: put every object in its channel
        for object in objects:
            cell = self.grid_cell(object, left, player_row)
            if cell is None:
                continue
            row, col = cell
            type_id = object['type_id']

            if type_id in TERRAIN:
                terrain_channel[row][col] = TERRAIN[type_id]   # 1 solid, 2 breakable, 3 platform, 4 hazard, 5 gun module
            elif type_id in ENEMY_INDEX:
                enemy_channel[row][col] = ENEMY_INDEX[type_id]
            elif type_id in PROJECTILE:
                projectile_channel[row][col] = 1

        self.last_observation = np.array([terrain_channel, enemy_channel, projectile_channel], dtype=np.uint8)
        return self.last_observation

    def get_observation(self, scan=True):
        """The grid plus the player stats. None when we are not in a level.
        scan=False never scans the memory (1 s, and all the games wait for it), see get_level_observation"""
        # The list head changes when a level loads (the old objects are freed), so a failed read or a missing
        # player/camera means self.head is probably stale: find it again once and retry
        try:
            grid = self.get_grid()
            self.check_position()
        except Exception as error:
            self.last_error = repr(error)
            grid = None
        if grid is None:
            try:
                self.head = self.reader.find_head(scan=scan)
                grid = self.get_grid()
                self.check_position()
            except Exception as error:
                self.last_error = repr(error)
                grid = None
        if grid is None:
            self.last_observation = None
            return None

        try:
            stats = self.reader.get_stats(self.stats)
            problem = self.stats_problem(stats)
        except Exception as error:
            problem = f"could not read it ({error!r})"
        if problem:
            self.note(f"stats block at {self.stats if self.stats is None else hex(self.stats)} rejected: {problem}")
            self.stats = self.reader.find_stats(self.stats_ok)     # the stat block moved, or it was a wrong one
            self.note("no stats block that looks right was found" if self.stats is None
                      else f"new stats block at {self.stats:#x}")
            if self.stats is None:
                self.last_observation = None
                return None
            stats = self.reader.get_stats(self.stats)
        self.last_stats = stats
        return {
            'grid': grid,
            # The grid is centered on the camera, not on the player, so where the player is comes in raw (pixels)
            'stats': self.clean([stats['hp'], stats['ammo'], stats['gems'],
                                 self.last_info['player_x'], self.last_info['player_y']]),
            'upgrades': self.clean(stats['upgrades']),
            'gun': self.clean(stats['gun']),
        }

    def check_position(self):
        """The player's x and y come from the object list, and nothing checked them. A stale list can have garbage in
        them: a few thousand such steps (x = -1e6) once made the normalizer's player x std go from 34 to 7600, so the
        model could not see where the player was anymore. This raises like a missing player does, so the list is read again"""
        x, y = self.last_info['player_x'], self.last_info['player_y']
        if not (PLAYER_X_RANGE[0] <= x <= PLAYER_X_RANGE[1] and PLAYER_Y_RANGE[0] <= y <= PLAYER_Y_RANGE[1]):   # nan fails too
            self.note(f"player position ({x}, {y}) is not possible, reading the objects again")
            raise RuntimeError(f"player position ({x}, {y}) is not possible")

    def stats_problem(self, stats):
        """None when this looks like the player's stat block, else what is wrong with it. A wrong block (a stale copy
        in freed memory) is full of garbage: one number too big for a float32 turns into inf, and that ruined the
        normalizer of a whole run"""
        numbers = np.array([stats['hp'], stats['ammo'], stats['gems']] + stats['upgrades'] + stats['gun'], dtype=np.float64)
        if not np.isfinite(numbers).all():
            return f"{int((~np.isfinite(numbers)).sum())} numbers are nan or inf, hp {stats['hp']}"
        if np.abs(numbers).max() >= 1e6:
            return f"a number is {np.abs(numbers).max():.3g}, hp {stats['hp']}, gun {np.round(stats['gun'], 2).tolist()}"
        real_hp = self.reader.read_global(HP)
        if stats['hp'] != real_hp:
            return f"hp is {stats['hp']} but the game says {real_hp}"
        return None

    def stats_ok(self, stats, address=None):
        """For find_stats: also tells in the log about every candidate that is turned down"""
        problem = self.stats_problem(stats)
        if problem:
            self.note(f"candidate at {address:#x} turned down: {problem}")
        return problem is None

    def note(self, message):
        """A line in train.log, to find out how often a wrong stats block is read and what it looks like. Only the
        first 50 of a game, so a block that is always wrong does not fill the disk"""
        self.notes += 1
        if self.notes <= 50:
            with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train.log"), "a", encoding="utf-8") as file:
                file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  game {self.rank}: {message}\n")

    @staticmethod
    def clean(numbers):
        """float32 for the model, and never nan or inf, whatever the memory had"""
        numbers = np.nan_to_num(np.array(numbers, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(numbers, -1e6, 1e6).astype(np.float32)

    # --- gym api ------------------------------------------------------------------------------------------
    def read_state(self):
        """The numbers the rewards are made of"""
        return {'hp': self.reader.read_global(HP), 'gems': self.reader.read_global(GEMS),
                'level': self.reader.read_global(LEVEL), 'y': self.reader.read_global(PLAYER_Y)}

    def hold(self, keys):
        """Press and release keys so that exactly `keys` are down"""
        for key in self.held - keys:
            self.reader.key_up(key)
        for key in keys - self.held:
            self.reader.key_down(key)
        self.held = keys

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed, options=options)
        reader = self.reader

        reader.set_speed(NORMAL_SPEED)        # normal speed, so that we can stop on the first frame of the level
        reader.resume()                       # the game has to run for the hotkeys to work
        self.hold(set())
        try:
            # The debug hotkeys only work while global.debugMode is 1: R restarts the run (and puts you on the
            # surface), 1 goes to the first level. Both turn debugMode off again, so set it before each key.
            # (no sleep after the write, it is a memory write the game sees on its next frame. Tested: half the reset time,
            # and a key held shorter than 0.05 s starts the level on a different frame)
            reader.write_global(DEBUG_MODE, 1)
            reader.tap_key(0x52)              # R
            self.wait_until(lambda: reader.read_global(DEATH) == 0 and reader.read_global(LEVEL) == 0
                            and reader.read_global(HP) == reader.read_global(HP_MAX) and reader.read_global(GEMS) == 0)

            start = time.time()
            while time.time() - start < 5 and reader.read_global(LEVEL) != 1:
                reader.write_global(DEBUG_MODE, 1)
                reader.tap_key(0x31)          # 1
                self.wait_until(lambda: reader.read_global(LEVEL) == 1, 0.25, interval=0)   # spin, to stop on time
            reader.pause()                    # right on the first frame of the level, the same one every time
        finally:
            reader.write_global(DEBUG_MODE, 0)

        start = time.time()                   # all the objects are new. The level can still be loading, so retry
        while True:
            try:
                self.head = reader.find_head()
                break
            except RuntimeError:
                if time.time() - start > 5:
                    raise
                reader.resume()               # the objects are not there yet: run one more frame
                reader.wait_frames(1)
                reader.pause()
        if self.stats is None or not self.stats_ok(reader.get_stats(self.stats), self.stats):
            self.stats = reader.find_stats(self.stats_ok)  # first run, or the stat block moved
        reader.set_speed(GAME_SPEED)
        self.previous = self.read_state()
        self.max_y = self.previous['y']
        self.level_frames = 0                 # game frames spent in the current level
        self.episode = {'depth': 0.0, 'gems': 0.0, 'hits': 0, 'levels': 0}
        return self.get_level_observation(), {}

    def get_level_observation(self):
        """The observation of the level. When there is no player we are in a menu (the upgrade choice) or loading:
        the model does not play those, we press jump, which picks the first choice, until the level is back."""
        observation = None
        for attempt in range(MENU_TRIES):
            # No memory scan at first: in a menu or while loading there is no player to find, so it would only make
            # every game wait about a second per try. The scan stays as the last resort for a head that was lost
            observation = self.get_observation(scan=attempt >= SCAN_AFTER)
            if observation is not None or self.reader.read_global(DEATH) == 1:
                break
            self.reader.ensure_speed()
            self.reader.resume()
            self.reader.key_down(KEY_SPACE)   # a tap measured in frames, so it is the same at any speed
            self.reader.wait_frames(3)
            self.reader.key_up(KEY_SPACE)
            self.reader.wait_frames(7)
            self.reader.pause()
            self.menu_presses += 1
        if observation is None:
            observation = self.last_full_observation    # dead, or the level did not come back: repeat the last one
        self.last_full_observation = observation
        return observation

    def wait_until(self, condition, timeout=5.0, interval=0.01):
        start = time.time()
        while time.time() - start < timeout:
            if condition():
                return True
            if interval:
                time.sleep(interval)
        return False

    def step(self, action):
        horizontal, jump = action
        keys = set()
        if HORIZONTAL_KEYS[horizontal] is not None:
            keys.add(HORIZONTAL_KEYS[horizontal])
        if jump:
            keys.add(KEY_SPACE)

        # The game is frozen between steps: change the keys, let it run FRAME_SKIP frames, freeze it again
        self.hold(keys)
        self.reader.ensure_speed()
        self.reader.resume()
        frames = self.reader.wait_frames(FRAME_SKIP)
        self.reader.pause()

        state, before = self.read_state(), self.previous
        reward = TIME_PENALTY
        self.level_frames += frames
        if state['level'] != before['level']:       # y restarts at the top of each level
            self.level_frames = 0
            self.max_y = state['y']
            if state['level'] > before['level']:
                reward += NEW_LEVEL_REWARD
                self.episode['levels'] += 1
        elif state['y'] > self.max_y:                # only new depth is rewarded, so bouncing doesn't farm it
            reward += DEPTH_REWARD * (state['y'] - self.max_y) / Y_STEP
            self.episode['depth'] += state['y'] - self.max_y
            self.max_y = state['y']
        if state['hp'] < before['hp']:
            reward += HIT_PENALTY
            self.episode['hits'] += 1
        if state['gems'] > before['gems']:           # spending gems in shops is not penalized
            reward += GEM_REWARD * (state['gems'] - before['gems'])
            self.episode['gems'] += state['gems'] - before['gems']
        self.previous = state

        terminated = self.reader.read_global(DEATH) == 1
        if terminated:
            reward += DEATH_PENALTY
        truncated = not terminated and self.level_frames >= LEVEL_TIME_LIMIT   # out of time, not a death
        observation = self.get_level_observation()
        return observation, reward, terminated, truncated, {**state, **self.episode, 'frames': frames, 'menu_presses': self.menu_presses}

    def equipped_upgrades(self):
        """Names of the upgrades whose flag is set. Flag slot i belongs to upgrade id 20 - i."""
        flags = self.last_stats.get('upgrades', [])
        return [UPGRADE_NAMES.get(20 - slot, f"id {20 - slot}") for slot, flag in enumerate(flags) if flag]

    def render(self):
        """Human mode: redraw the last observation in the terminal, in the same place every frame."""
        if self.render_mode != "human":
            return

        if not self._screen_ready:
            os.system("")                              # makes Windows terminals understand the cursor codes
            sys.stdout.write("\x1b[2J\x1b[?25l")       # clear the screen, hide the cursor
            self._screen_ready = True

        now = time.perf_counter()
        fps = 1 / (now - self._last_frame) if self._last_frame else 0
        self._last_frame = now

        grid, info = self.last_observation, self.last_info
        lines = [f"DOWNWELL GRID   {fps:4.1f} fps   (Ctrl+C to quit)"]

        if grid is None:
            lines.append("No observation yet, or not in a level (menu / loading), waiting...")
            if self.last_error:
                lines.append(f"last error: {self.last_error}")
        else:
            lines.append(f"player ({info['player_x']:7.1f}, {info['player_y']:7.1f})   "
                         f"camera ({info['camera_x']:6.1f}, {info['camera_y']:7.1f})   objects {info['objects']}")
            if self.last_stats:
                lines.append(f"hp {self.last_stats['hp']:.0f}   ammo {self.last_stats['ammo']:.0f}/"
                             f"{self.last_stats['max_ammo']:.0f}   gems {self.last_stats['gems']:.0f}   "
                             f"upgrades {self.equipped_upgrades()}")
            if self.last_stats:
                lines.append("gun " + " ".join(f"{value:g}" for value in self.last_stats['gun']))
            lines.append(f"cells: terrain {int((grid[0] > 0).sum()):3}   enemy {int((grid[1] > 0).sum()):2}   "
                         f"projectile {int(grid[2].sum()):2}")
            lines.append(" +" + "-" * (GRID_COLS * 2) + "+")
            for row in range(GRID_ROWS):
                cells = ""
                for col in range(GRID_COLS):
                    if row == ROWS_ABOVE and col == info['player_col']:
                        cells += PLAYER_CELL
                    elif grid[2, row, col]:
                        cells += PROJECTILE_CELL
                    elif grid[1, row, col]:
                        cells += ENEMY_CELLS[ENEMY_KIND_OF_INDEX[grid[1, row, col]]]
                    else:
                        cells += TERRAIN_CELLS[grid[0, row, col]]
                lines.append((">" if row == ROWS_ABOVE else " ") + "|" + cells + "|")
            lines.append(" +" + "-" * (GRID_COLS * 2) + "+")
            lines.append(f" {PLAYER_CELL}player  {TERRAIN_CELLS[1]}solid  {TERRAIN_CELLS[2]}breakable  "
                         f"{TERRAIN_CELLS[3]}platform  {TERRAIN_CELLS[4]}hazard  {ENEMY_CELLS[1]}stompable  {ENEMY_CELLS[2]}unstompable  {ENEMY_CELLS[3]}boss  "
                         f"{PROJECTILE_CELL}projectile  {TERRAIN_CELLS[5]}gun module")

        # \x1b[H = cursor to the top left, \x1b[K = clear the rest of the line, \x1b[J = clear below the frame
        sys.stdout.write("\x1b[H" + "\x1b[K\n".join(lines) + "\x1b[K\x1b[J")
        sys.stdout.flush()

    def close(self):
        try:
            self.hold(set())
            self.reader.resume()   # never leave the game frozen
        except Exception:
            pass
        if self.process is not None:
            self.process.terminate()
            self.process = None
        if self._screen_ready:
            sys.stdout.write("\x1b[?25h\n")            # show the cursor again
            sys.stdout.flush()
            self._screen_ready = False


if __name__ == "__main__":
    # python env.py: random actions, to see in the terminal what the model would get
    # The same loop a training script uses: reset once, then step (+ render), close on Ctrl+C
    env = DownwellEnv(render_mode="human")
    try:
        env.reset()
        while True:
            observation, reward, terminated, truncated, info = env.step(env.action_space.sample())
            env.render()
            if terminated or truncated:
                env.reset()
            time.sleep(1 / 20)   # about 20 steps per second, readable
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
