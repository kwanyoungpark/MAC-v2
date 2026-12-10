import dataclasses
from typing import Any

import jax
import numpy as np
from flax.core.frozen_dict import FrozenDict

def get_size(data):
    sizes = jax.tree_util.tree_map(lambda arr: len(arr), data)
    return max(jax.tree_util.tree_leaves(sizes))

def _value_scale(rewards, K, gamma):
    """Upper bound on |V| for K-step chunked rewards; value/critic heads are trained on V / scale."""
    r_max = float(np.max(np.abs(rewards)))
    if r_max == 0.0:
        return 1.0
    geom_sum = (1.0 - gamma ** K) / (1.0 - gamma) if gamma < 1.0 else float(K)
    return float(r_max * geom_sum / max(1.0 - gamma ** K, 1e-6))

def _to_float(x):
    return x.astype(np.float32) / 255.0 if x.dtype == np.uint8 else x

class Dataset(FrozenDict):

    @classmethod
    def create(cls, freeze=True, **fields):
        assert 'observations' in fields
        if freeze:
            jax.tree_util.tree_map(lambda arr: arr.setflags(write=False), fields)
        return cls(fields)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.size = get_size(self._dict)

    def get_subset(self, idxs):
        return jax.tree_util.tree_map(lambda arr: arr[idxs], self._dict)

def _split_timeouts(dataset):
    if 'timeouts' not in dataset:
        dataset = dataset.copy(add_or_replace={
            'timeouts': dataset['terminals'].copy(),
            'terminals': np.zeros_like(dataset['terminals']),
        })
    (terminal_locs,) = np.nonzero(dataset['timeouts'] > 0)
    initial_locs = np.concatenate([[0], terminal_locs[:-1] + 1])
    assert terminal_locs[-1] == dataset.size - 1
    return dataset, terminal_locs, initial_locs

def _success_masks(chunk_rewards, dataset_rewards):
    # Sparse -1/0 rewards: success when r >= 0. Positive-reward datasets: success when r > 0.
    if float(np.max(dataset_rewards)) > 0.0:
        any_success = np.any(chunk_rewards > 0.0, axis=0)
    else:
        any_success = np.any(chunk_rewards >= 0, axis=0)
    return 1.0 - any_success.astype(np.float32)

@dataclasses.dataclass
class ACDataset:
    """Samples (obs, K-step action chunk, discounted chunk reward, obs after K steps)."""

    dataset: Dataset
    config: Any

    def __post_init__(self):
        self.size = self.dataset.size
        K = self.config['action_chunking']
        self.dataset, self.terminal_locs, self.initial_locs = _split_timeouts(self.dataset)
        self.valid_idxs = np.concatenate([
            np.arange(start, end - K) for start, end in zip(self.initial_locs, self.terminal_locs)
        ])
        self.value_scale = _value_scale(self.dataset['rewards'], K, float(self.config['discount']))

    def sample(self, batch_size: int):
        K = self.config['action_chunking']
        idxs = np.random.choice(self.valid_idxs, size=batch_size)
        batch_idxs = np.stack([idxs + i for i in range(K + 1)], axis=0)
        _batch = self.dataset.get_subset(batch_idxs)
        rewards = _batch['rewards'][:-1]
        return {
            'observations': _to_float(_batch['observations'][0]),
            'next_observations': _to_float(_batch['observations'][-1]),
            'actions': np.concatenate(_batch['actions'][:K], axis=-1),
            'rewards': np.sum(rewards * np.power(self.config['discount'], np.arange(K)[:, None]), axis=0),
            'masks': _success_masks(rewards, self.dataset['rewards']),
            'scale': np.float32(self.value_scale),
        }

@dataclasses.dataclass
class LIBERODataset:
    """ACDataset for LIBERO: agent-view + wrist images and proprio (joint state + gripper)."""

    dataset: Dataset
    config: Any

    def __post_init__(self):
        self.size = self.dataset.size
        K = self.config['action_chunking']
        self.dataset, self.terminal_locs, self.initial_locs = _split_timeouts(self.dataset)
        self.valid_idxs = np.concatenate([
            np.arange(start, min(end - K + 2, self.size - K))
            for start, end in zip(self.initial_locs, self.terminal_locs)
        ])
        self.value_scale = _value_scale(self.dataset['rewards'], K, float(self.config['discount']))

    def sample(self, batch_size: int):
        K = self.config['action_chunking']
        idxs = np.random.choice(self.valid_idxs, size=batch_size)
        batch_idxs = np.stack([idxs + i for i in range(K + 1)], axis=0)
        _batch = self.dataset.get_subset(batch_idxs)

        def _proprio(t):
            return np.concatenate([_batch['joint_state'][t], _batch['state'][t][..., 6:8]], axis=-1).astype(np.float32)

        rewards = _batch['rewards'][:K]
        return {
            'observations': _to_float(_batch['observations'][0]),
            'next_observations': _to_float(_batch['observations'][-1]),
            'wrist_observations': _to_float(_batch['wrist_image'][0]),
            'next_wrist_observations': _to_float(_batch['wrist_image'][-1]),
            'proprio': _proprio(0),
            'next_proprio': _proprio(-1),
            'actions': np.concatenate(_batch['actions'][:K], axis=-1),
            'rewards': np.sum(rewards * np.power(self.config['discount'], np.arange(K)[:, None]), axis=0),
            'masks': _success_masks(rewards, self.dataset['rewards']),
            'scale': np.float32(self.value_scale),
        }
