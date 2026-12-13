# Downwell RL

A PPO agent that learns to play [Downwell](https://downwellgame.com/) from the game's memory, without screen
capture. The game is compiled with YoYo Compiler (native code), so the objects, variables and controls were
reverse engineered.

![The trained agent playing Downwell](assets/gameplay.gif)

## Results

About 70 million steps, which is roughly 40 days of game time, played by 10 games at once.
Averages per game, from the training logs:

|                  | First 1M steps | Last 2M steps |
|------------------|---------------:|--------------:|
| Levels finished  |           0.28 |          1.56 |
| Depth (pixels)   |          4,067 |        10,430 |
| Gems             |            105 |           305 |
| Episode reward   |             22 |           123 |

Rewards and the learning rate were adjusted during the run, so the reward row is only a rough comparison.

## How it works

- **Seeing:** the room's instance list is walked in memory. Every object's type and position goes into a
  grid around the player. HP, ammo, gems, upgrades and the gun come from the game's variables.
- **Acting:** key presses are posted to the game window, so the games do not need focus.
- **Stepping:** the game process is suspended between steps, then runs exactly 3 frames. The game speed
  is raised in memory, so training runs faster than real time.
- **Resetting:** the game's own debug hotkeys restart the run.

| Observation | Shape | Content |
|---|---|---|
| `grid` | 3 × 15 × 11 | terrain, enemy type, projectiles |
| `stats` | 5 | hp, ammo, gems, player x, player y |
| `upgrades` | 21 | one flag per upgrade |
| `gun` | 18 | numbers that change with the gun module |

The last 4 observations are stacked so the model can see movement. Every enemy type gets its own learned
embedding ([extractor.py](extractor.py)). Actions are two groups that can be held together: nothing / left /
right, and jump (shoot when in the air).

| Reward | Value |
|---|---|
| New depth, per tile | +0.1 |
| Finishing a level | +15 |
| Gem | +0.15 |
| Hit taken | -1 |
| Death | -5 |
| Every step | -0.002 |

## Requirements

- Windows
- Downwell, the DRM-free (GOG) build. The memory addresses are specific to that exe, and other builds
  (including Steam) have not been tested. The game is not included.
- Python 3.11

```powershell
pip install -r requirements.txt
```

The game is expected in `C:\GOG Games\Downwell`. If yours is somewhere else:

```powershell
$env:DOWNWELL_DIR = "D:\gog\Downwell"
```

Each game started by these scripts gets its own save folder, so your real save is not touched.

## Usage

| Command | What it does |
|---|---|
| `python train.py` | Train, or continue from the newest checkpoint. Ctrl+C saves and exits |
| `python viewer.py` | In a second terminal: what every training game's model sees |
| `python watch.py` | Watch the newest checkpoint play at normal speed |
| `python watch.py path\to\model.zip` | Watch a specific checkpoint (its `.pkl` normalizer next to it) |
| `python env.py` | Random actions, with the observation drawn in the terminal |

Settings such as the number of games (`N_ENVS`) and the checkpoint backup folder (`BACKUP`) are at the top of
[train.py](train.py).

## Trained model

The final model (69.7 million steps) and its normalizer are in [models](models). Both files are needed:

```powershell
python watch.py models\ppo2_downwell_69722519_steps.zip
```

These files are loaded with Python's pickle, which can run code, so only load model files from a source you trust.

## Reverse engineering

| File | What it shows |
|---|---|
| [WellHacker.py](WellHacker.py) | Reading objects and variables, controlling the process |
| [analysis/find_debug_hotkeys.py](analysis/find_debug_hotkeys.py) | Static: finding the debug variable and hotkeys in the exe |
| [analysis/discover_instance_fields.py](analysis/discover_instance_fields.py) | Dynamic: working out the layout of a game object |
| [analysis/walk_global_variable.py](analysis/walk_global_variable.py) | From a variable id to its address in memory |

## Limitations

- Which enemies can be stomped is inferred from their names. This only affects the symbols drawn in the terminal,
  because the model learns each enemy type by itself.
- What each of the 18 gun numbers means is not known.
- The player's stats block is found by a signature scan, then checked against the game's `playerHp`.

## Disclaimer

A personal learning project, not affiliated with Moppin or Devolver Digital. No game files are included.
