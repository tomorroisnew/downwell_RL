"""How the model reads its observation (used by train.py).

The enemy channel of the grid holds a number for every enemy type. A number can not be fed to the network as it is:
it would think enemy 80 is "more" than enemy 79, which means nothing. So every number gets a small list of values
of its own (an embedding) that the network learns, and enemies that behave the same end up with similar lists.
The rest of the observation is fed as it was before.
"""
import torch
import torch.nn as nn
from stable_baselines3.common.preprocessing import get_flattened_obs_dim
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

CHANNELS = 3   # terrain, enemy, projectile, in this order. The frame stack repeats them: frame 0's three, frame 1's three...


class DownwellExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, n_frames=4, n_enemies=1, embedding=8):
        """n_enemies counts the 'no enemy' too (number 0), which gets a list of zeros that is never changed."""
        super().__init__(observation_space, features_dim=1)
        self.n_frames = n_frames
        self.enemy_embedding = nn.Embedding(n_enemies, embedding, padding_idx=0)

        frames_channels, rows, cols = observation_space["grid"].shape
        assert frames_channels == n_frames * CHANNELS, "the grid is not n_frames * 3 channels"
        self.rows, self.cols = rows, cols
        self.other_keys = [key for key in observation_space.spaces if key != "grid"]

        cells = n_frames * rows * cols
        self._features_dim = (cells * embedding      # the enemies
                              + cells * 2            # terrain and projectile, as numbers
                              + sum(get_flattened_obs_dim(observation_space[key]) for key in self.other_keys))

    def forward(self, observations):
        grid = observations["grid"]
        frames = grid.reshape(grid.shape[0], self.n_frames, CHANNELS, self.rows, self.cols)
        terrain, enemy, projectile = frames[:, :, 0], frames[:, :, 1], frames[:, :, 2]
        enemies = self.enemy_embedding(enemy.round().long())   # (batch, frames, rows, cols, embedding)
        parts = [terrain.flatten(1), projectile.flatten(1), enemies.flatten(1)]
        parts += [observations[key].flatten(1) for key in self.other_keys]
        return torch.cat(parts, dim=1)
