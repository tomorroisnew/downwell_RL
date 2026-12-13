"""Train PPO on Downwell with several games at once.

    python train.py       starts fresh, or continues from the newest checkpoint
    Ctrl+C                saves a checkpoint, closes the games and exits (press twice to force quit)

Made to run for days: a game that crashes or freezes is replaced while the others keep going, and if the training
itself dies or hangs it is started again from the newest checkpoint. Restarts are written to train.log
"""
import ctypes
import glob
import os
import pickle
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import zipfile
from ctypes import wintypes

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, CheckpointCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecFrameStack, VecMonitor, VecNormalize

from env import DownwellEnv, LEVEL, ENEMY_IDS
from extractor import DownwellExtractor
from viewer import ShareView

N_ENVS = 10
WINDOW_COLUMNS = 5                # 10 games = 2 rows of 5
TOTAL_TIMESTEPS = 100_000_000
CHECKPOINT_EVERY = 500_000        # steps of all the games together
FRAME_STACK = 4                   # lets the model see movement

HERE = os.path.dirname(os.path.abspath(__file__))
CHECKPOINTS = os.path.join(HERE, "checkpoints")
BACKUP = r"D:\downwell_checkpoints"
BACKUP_HOURS = 24                 # how often the checkpoints are moved to BACKUP, the drive can sleep in between
LOGS = os.path.join(HERE, "tensorboard")
INSTANCES = os.path.join(HERE, "downwell_instances")
PREFIX = "ppo2_downwell"   # a new observation: the old checkpoints do not fit, and "ppo_downwell_*" does not match this
LOG_FILE = os.path.join(HERE, "train.log")
STOP_FILE = os.path.join(HERE, "stop")        # made by Ctrl+C
HEARTBEAT = os.path.join(HERE, "heartbeat")   # touched while training runs, so that a hang can be noticed

FROZEN_STEPS = 20        # steps in a row (about 10 s) without a new game frame = the game is frozen
HANG_SECONDS = 600       # no training step for this long = restart everything
RESTART_DELAY = 10


def log(message):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {message}"
    print(line, flush=True)
    with open(LOG_FILE, "a", encoding="utf-8") as file:
        file.write(line + "\n")


class KeepWindowInPlace(gym.Wrapper):
    """Keeps the game window in its cell of a grid that fills the screen (without the taskbar). It has to be checked
    all the time because the game puts its own window size back when a level loads."""

    def __init__(self, env, rank):
        super().__init__(env)
        user32 = ctypes.windll.user32
        area = wintypes.RECT()
        user32.SystemParametersInfoW(0x30, 0, ctypes.byref(area), 0)   # SPI_GETWORKAREA
        rows = -(-N_ENVS // WINDOW_COLUMNS)
        width = (area.right - area.left) // WINDOW_COLUMNS
        height = (area.bottom - area.top) // rows
        self.cell = (area.left + (rank % WINDOW_COLUMNS) * width, area.top + (rank // WINDOW_COLUMNS) * height,
                     width, height)
        self.arrange()

    def arrange(self):
        user32 = ctypes.windll.user32
        window = self.env.unwrapped.reader._window()
        now = wintypes.RECT()
        user32.GetWindowRect(window, ctypes.byref(now))
        x, y, width, height = self.cell
        if (now.left, now.top, now.right - now.left, now.bottom - now.top) != self.cell:
            # 0x4014 = don't wait for the (frozen) game to answer, don't take focus, don't change the window order
            user32.SetWindowPos(window, 0, x, y, width, height, 0x4014)

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self.arrange()
        return result

    def step(self, action):
        self.arrange()   # before the step: the game only handles the request while it is running
        return self.env.step(action)


class RestartCrashedGame(gym.Wrapper):
    """When the game crashes or freezes, start a new one. The episode ends as truncated (not as a death, so the
    model is not punished for it) and the other games never notice."""

    def __init__(self, make_game, rank):
        super().__init__(make_game())
        self.make_game = make_game
        self.rank = rank
        self.frozen = 0
        self.last_observation = None
        self.last_info = {"depth": 0.0, "gems": 0.0, "hits": 0, "levels": 0}

    def restart(self):
        log(f"game {self.rank} failed, starting a new one:\n{traceback.format_exc()}")
        try:
            self.env.close()
        except Exception:
            pass
        while True:   # keep trying, there is nothing better to do at 3 in the morning
            try:
                self.env = self.make_game()
                self.frozen = 0
                return
            except Exception as error:
                log(f"game {self.rank} did not start ({error}), trying again")
                time.sleep(RESTART_DELAY)

    def reset(self, **kwargs):
        while True:
            try:
                observation, info = self.env.reset(**kwargs)
                if observation is None or self.env.unwrapped.reader.read_global(LEVEL) != 1:
                    raise RuntimeError("reset did not reach level 1")
                self.last_observation = observation
                return observation, info
            except Exception:
                self.restart()

    def step(self, action):
        try:
            observation, reward, terminated, truncated, info = self.env.step(action)
            self.frozen = self.frozen + 1 if info["frames"] == 0 and not terminated else 0
            if self.frozen >= FROZEN_STEPS or self.env.unwrapped.process.poll() is not None:
                raise RuntimeError("the game is frozen or has closed")
            self.last_observation, self.last_info = observation, info
            return observation, reward, terminated, truncated, info
        except Exception:
            self.restart()
            return self.last_observation, 0.0, False, True, dict(self.last_info)


def make_env(rank):
    def _init():
        ctypes.windll.user32.SetProcessDPIAware()   # real pixels, also when Windows scaling is on
        env = RestartCrashedGame(lambda: KeepWindowInPlace(DownwellEnv(rank=rank, root=INSTANCES), rank), rank)
        return ShareView(env, rank)   # the time limit per level is in env.py
    return _init


class StopWhenAsked(BaseCallback):
    """Stops between two steps once the supervisor made the stop file (Ctrl+C), and shows that we are still alive.
    Ctrl+C does not reach this process: it would interrupt the talking with the games halfway through."""

    def _on_step(self):
        if self.n_calls % 100 == 1:
            with open(HEARTBEAT, "w"):
                pass
        return not os.path.exists(STOP_FILE)


class DownwellStats(BaseCallback):
    """What happened in the finished episodes, next to the reward in TensorBoard."""

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                for key in ("depth", "gems", "hits", "levels"):
                    self.logger.record_mean(f"downwell/{key}", info[key])
        return True


def move_checkpoints_to_backup():
    """Once every BACKUP_HOURS, move the checkpoints to the other drive. The newest one stays here, so that
    restarting never has to wake that drive up. Each file is copied under a temporary name first, so a power cut
    never leaves half a file that looks complete."""
    # When the last backup was, remembered in a file so that restarts do not start the day over
    marker = os.path.join(CHECKPOINTS, "last_backup")
    if not os.path.exists(marker):
        os.makedirs(CHECKPOINTS, exist_ok=True)
        open(marker, "w").close()
    if time.time() - os.path.getmtime(marker) < BACKUP_HOURS * 3600:
        return
    try:
        os.makedirs(BACKUP, exist_ok=True)
        steps = {path: int(re.search(r"_(\d+)_steps\.", path).group(1))
                 for path in glob.glob(os.path.join(CHECKPOINTS, f"{PREFIX}_*_steps.*"))}
        files = [path for path in steps if steps[path] < max(steps.values())]
        for path in files:
            target = os.path.join(BACKUP, os.path.basename(path))
            shutil.copyfile(path, target + ".tmp")
            os.replace(target + ".tmp", target)
        for path in files:   # only after everything arrived
            os.remove(path)
        os.utime(marker)
        log(f"moved {len(files)} checkpoint files to {BACKUP}")
    except OSError as error:   # drive full or missing: keep them here and keep training
        os.utime(marker, (time.time(), time.time() - (BACKUP_HOURS - 1) * 3600))   # try again in an hour
        log(f"could not back up the checkpoints ({error})")


class BackupCheckpoints(BaseCallback):
    def _on_step(self):
        if self.n_calls % 100 == 0:
            move_checkpoints_to_backup()
        return True


def normalizer_is_sane(normalize):
    """A normalizer (or the path of a saved one) whose running averages are nan or inf is ruined for good: everything
    it touches becomes nan. Such a checkpoint is never saved and never continued from."""
    try:
        if isinstance(normalize, str):
            with open(normalize, "rb") as file:
                normalize = pickle.load(file)
        everything = list(normalize.obs_rms.values()) + [normalize.ret_rms]
        return all(np.isfinite(rms.mean).all() and np.isfinite(rms.var).all() for rms in everything)
    except Exception:
        return False


def latest_checkpoint():
    """(model path, normalization path, steps) of the newest checkpoint that has both files, or None."""
    found = []
    # the backup is only looked at when there is nothing here, to not wake that drive up
    folder = CHECKPOINTS if glob.glob(os.path.join(CHECKPOINTS, f"{PREFIX}_*_steps.zip")) else BACKUP
    for model_path in glob.glob(os.path.join(folder, f"{PREFIX}_*_steps.zip")):
        steps = int(re.search(r"_(\d+)_steps\.zip$", model_path).group(1))
        normalize_path = os.path.join(folder, f"{PREFIX}_vecnormalize_{steps}_steps.pkl")
        # a power cut in the middle of saving leaves a broken file, skip those
        if os.path.exists(normalize_path) and os.path.getsize(normalize_path) and zipfile.is_zipfile(model_path):
            found.append((steps, model_path, normalize_path))
    for steps, model_path, normalize_path in sorted(found, reverse=True):   # the newest one that is not ruined
        if normalizer_is_sane(normalize_path):
            return model_path, normalize_path, steps
        log(f"skipping {os.path.basename(model_path)}: its normalizer has nan or inf in it")
    return None


def train():
    checkpoint = latest_checkpoint()
    games = VecMonitor(SubprocVecEnv([make_env(i) for i in range(N_ENVS)]))
    # The grid and the upgrade flags are already small numbers, stats and gun are not, so those get normalized
    if checkpoint:
        normalize = VecNormalize.load(checkpoint[1], games)
    else:
        normalize = VecNormalize(games, norm_obs_keys=["stats", "gun"], gamma=0.99)
    env = VecFrameStack(normalize, n_stack=FRAME_STACK,
                        channels_order={"grid": "first", "stats": "last", "upgrades": "last", "gun": "last"})

    if checkpoint:
        model = PPO.load(checkpoint[0], env=env, device="cpu", tensorboard_log=LOGS, learning_rate=1e-4)
        print(f"Continuing from {checkpoint[0]} ({model.num_timesteps:,} steps)")
    else:
        model = PPO("MultiInputPolicy", env, device="cpu", tensorboard_log=LOGS, verbose=1,
                    n_steps=512, batch_size=1280, n_epochs=4, learning_rate=2.5e-4,
                    gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.01,
                    policy_kwargs=dict(net_arch=[256, 256], features_extractor_class=DownwellExtractor,
                                       features_extractor_kwargs=dict(n_frames=FRAME_STACK,
                                                                      n_enemies=len(ENEMY_IDS) + 1)))   # + 'no enemy'
        print("Starting a new run")

    callbacks = CallbackList([
        StopWhenAsked(),
        DownwellStats(),
        CheckpointCallback(save_freq=max(CHECKPOINT_EVERY // N_ENVS, 1),   # counted per game
                           save_path=CHECKPOINTS, name_prefix=PREFIX, save_vecnormalize=True),
        BackupCheckpoints(),   # after the one that saves
    ])

    try:
        model.learn(total_timesteps=max(TOTAL_TIMESTEPS - model.num_timesteps, 0), callback=callbacks,
                    tb_log_name="PPO", reset_num_timesteps=checkpoint is None)
    finally:   # also when something crashed, so the progress is not lost
        os.makedirs(CHECKPOINTS, exist_ok=True)
        steps = model.num_timesteps
        if normalizer_is_sane(normalize):
            model.save(os.path.join(CHECKPOINTS, f"{PREFIX}_{steps}_steps"))
            normalize.save(os.path.join(CHECKPOINTS, f"{PREFIX}_vecnormalize_{steps}_steps.pkl"))
            print(f"Saved checkpoint at {steps:,} steps")
        else:
            print("Not saving: the normalizer has nan or inf in it")
    # Not reached after a crash: closing can then wait forever on a dead game, the supervisor's job kills them all
    games.close()


def kill_on_close_job():
    """A Windows job: every process in it (and every process those start) is killed when the job is closed, also
    when the python that made it is killed. This is why no game can be left behind."""
    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("Basic", BasicLimits), ("IoInfo", ctypes.c_uint64 * 6), ("Memory", ctypes.c_size_t * 4)]

    kernel32 = ctypes.windll.kernel32
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    kernel32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    kernel32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
    job = kernel32.CreateJobObjectW(None, None)
    limits = ExtendedLimits()
    limits.Basic.LimitFlags = 0x2000   # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
    if not kernel32.SetInformationJobObject(job, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
        raise ctypes.WinError()
    return job


def supervise(command):
    """Run the training in its own process and start it again whenever it dies or stops making progress."""
    stop = []

    def request_stop(*_):
        stop.append(True)
        if len(stop) == 1:
            print("\nStopping and saving... (Ctrl+C again to force quit)", flush=True)
            with open(STOP_FILE, "w"):
                pass

    signal.signal(signal.SIGINT, request_stop)
    kernel32 = ctypes.windll.kernel32

    while True:
        if os.path.exists(STOP_FILE):
            os.remove(STOP_FILE)      # left over from the last time
        job = kill_on_close_job()
        # in its own process group Ctrl+C is switched off, for the training and everything it starts
        child = subprocess.Popen(command, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        if stop:
            open(STOP_FILE, "w").close()
        if not kernel32.AssignProcessToJobObject(job, int(child._handle)):
            raise ctypes.WinError()
        started = time.time()
        while child.poll() is None:
            time.sleep(1)
            if len(stop) > 1:
                break
            beat = os.path.getmtime(HEARTBEAT) if os.path.exists(HEARTBEAT) else 0
            if time.time() - max(beat, started) > HANG_SECONDS:
                log(f"no progress for {HANG_SECONDS} s, killing the training")
                break
        code = child.poll()
        kernel32.CloseHandle(job)   # kills whatever is left: workers and games
        child.wait()
        if code == 0 or stop:
            return
        log(f"training stopped unexpectedly (exit code {code}), restarting in {RESTART_DELAY} s")
        time.sleep(RESTART_DELAY)
        if stop:
            return


if __name__ == "__main__":   # needed on Windows, every game runs in its own python process
    if "--train" in sys.argv:
        train()
    else:
        supervise([sys.executable, os.path.abspath(__file__), "--train"])
