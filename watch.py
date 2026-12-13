"""Watch a checkpoint play Downwell, like a human would see it: one game, normal speed, a normal window.

    python watch.py                          the newest checkpoint
    python watch.py 4700000                  the checkpoint of that many steps (looked for in checkpoints, then in the backup)
    python watch.py path\\to\\model.zip        a specific file (the normalizer .pkl has to be next to it)
    python watch.py model.zip --normalize other.pkl    when the normalizer has another name or place
    python watch.py --deterministic          always the most likely action, instead of picking at random like in training
    python watch.py --game-dir "D:\\gog\\Downwell"      where the game is on this pc (env.py has the server's)

Ctrl+C closes the game. It does not learn anything and does not touch the checkpoints or the training games.
"""
import argparse
import glob
import os
import re

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack, VecNormalize

import env as game
from train import CHECKPOINTS, BACKUP, FRAME_STACK, PREFIX, latest_checkpoint

WATCH_INSTANCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), "watch_instances")   # its own save folder


def find_checkpoint(what, normalize=None):
    """(model path, normalization path) from nothing (the newest), a number of steps or a path."""
    if what is None:
        found = latest_checkpoint()
        if found is None:
            raise SystemExit("No checkpoint found")
        return found[0], found[1]
    if what.isdigit():
        for folder in (CHECKPOINTS, BACKUP):
            model_path = os.path.join(folder, f"{PREFIX}_{what}_steps.zip")
            if os.path.exists(model_path):
                return model_path, os.path.join(folder, f"{PREFIX}_vecnormalize_{what}_steps.pkl")
        steps = sorted(int(re.search(r"_(\d+)_steps", path).group(1))
                       for folder in (CHECKPOINTS, BACKUP) for path in glob.glob(os.path.join(folder, f"{PREFIX}_*_steps.zip")))
        raise SystemExit(f"No checkpoint with {what} steps. There are: {steps}")
    if not os.path.isfile(what):
        raise SystemExit(f"{what} does not exist")
    # The normalizer is saved next to the model as <prefix>_vecnormalize_<steps>_steps.pkl, with the prefix of the file
    # that was given (a copy with another prefix works too). With another name: pass it with --normalize
    folder, name = os.path.split(what)
    match = re.match(r"(.*?)_(\d+)_steps\.zip$", name)
    if normalize:
        return what, normalize
    if match is None:
        raise SystemExit(f"Can not tell which normalizer belongs to {name}, give it with --normalize")
    return what, os.path.join(folder, f"{match.group(1)}_vecnormalize_{match.group(2)}_steps.pkl")


def watch():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?")
    parser.add_argument("--normalize", help="the vecnormalize .pkl, when it is not named like the model")
    parser.add_argument("--deterministic", action="store_true")
    parser.add_argument("--game-dir")
    arguments = parser.parse_args()

    if arguments.game_dir:
        game.GAME_DIR = arguments.game_dir
        game.GAME_EXE = os.path.join(arguments.game_dir, "Downwell.exe")
    game.GAME_SPEED = game.NORMAL_SPEED   # the speed of the real game instead of the fast one used for training

    model_path, normalize_path = find_checkpoint(arguments.checkpoint, arguments.normalize)
    if not os.path.isfile(normalize_path):
        raise SystemExit(f"The normalizer {normalize_path} does not exist, give it with --normalize")
    # The same wrappers as in train.py (without the ones that only help training), so the model sees the same numbers
    games = DummyVecEnv([lambda: game.DownwellEnv(rank=0, root=WATCH_INSTANCES)])
    normalize = VecNormalize.load(normalize_path, games)
    normalize.training = False      # do not change the averages the model was trained with
    normalize.norm_reward = False
    env = VecFrameStack(normalize, n_stack=FRAME_STACK,
                        channels_order={"grid": "first", "stats": "last", "upgrades": "last", "gun": "last"})
    model = PPO.load(model_path, env=env, device="cpu")
    print(f"Playing {os.path.basename(model_path)} ({model.num_timesteps:,} steps), "
          f"{'most likely action' if arguments.deterministic else 'random actions like in training'}. Ctrl+C to stop")

    try:
        observation = env.reset()
        episode = 0
        while True:
            action, _ = model.predict(observation, deterministic=arguments.deterministic)
            observation, reward, done, info = env.step(action)   # a new game starts by itself after a death
            if done[0]:
                episode += 1
                result = info[0]
                print(f"game {episode}: depth {result['depth']:.0f}  levels {result['levels']}  gems {result['gems']:.0f}  "
                      f"hits {result['hits']}")
    except KeyboardInterrupt:
        pass
    finally:
        env.close()


if __name__ == "__main__":
    watch()
