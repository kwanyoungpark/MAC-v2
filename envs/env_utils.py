import os

import numpy as np
import ogbench

from utils.datasets import Dataset

def libero_make_env_and_datasets(dataset_name, dataset_path, image_size=128, task_id=None):
    from envs.libero_env import LiberoMultiTaskEnv

    suite = dataset_name.replace('_no_noops', '')

    raw = dict(np.load(dataset_path))
    assert raw['image'].shape[1] == image_size, (
        f'.npz was converted at image_size={raw["image"].shape[1]}, requested {image_size}')

    raw['rewards'] = raw['terminals'].astype(np.float32) - 1.0

    if task_id is not None:
        env_task_id = int(task_id)
        # LIBERO's dataset task order differs from the benchmark's env task order. The map lives at
        # <LIBERO root>/lang_embeddings/, next to the processed/ dir holding the .npz.
        d2e_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(dataset_path))),
                                'lang_embeddings', f'{suite}_no_noops_d2e.npy')
        assert os.path.exists(d2e_path), f'missing dataset->env task map {d2e_path}'
        e2d = np.argsort(np.load(d2e_path).astype(np.int64))
        dataset_task_id = int(e2d[env_task_id])
        mask = raw['task_ids'] == dataset_task_id
        assert mask.sum() > 0, (
            f'no transitions for env_task_id={env_task_id} '
            f'(dataset_task_id={dataset_task_id})')
        for k in raw:
            raw[k] = raw[k][mask]
        print(f'[libero] filtered to env_task_id={env_task_id} '
              f'(dataset_task_id={dataset_task_id}): {mask.sum()} transitions')

    terminals = raw['terminals'].astype(bool)
    ep_end = np.where(terminals)[0]
    if ep_end.size == 0 or ep_end[-1] != terminals.size - 1:
        ep_end = np.concatenate([ep_end, [terminals.size - 1]])
    n_ep = ep_end.size
    n_val_ep = max(1, n_ep // 10)
    val_start_t = int(ep_end[n_ep - n_val_ep - 1]) + 1 if n_ep > n_val_ep else 0

    def pack(start, stop):
        sl = slice(start, stop)
        return Dataset.create(
            observations=raw['image'][sl],
            actions=np.clip(raw['actions'][sl].astype(np.float32), -1 + 1e-5, 1 - 1e-5),
            rewards=raw['rewards'][sl].astype(np.float32),
            terminals=raw['terminals'][sl].astype(np.float32),
            state=raw['state'][sl].astype(np.float32),
            joint_state=raw['joint_state'][sl].astype(np.float32),
            wrist_image=raw['wrist_image'][sl],
        )

    train_dataset = pack(0, val_start_t)
    val_dataset = pack(val_start_t, terminals.size)
    env = LiberoMultiTaskEnv(suite=suite, image_size=image_size, task_id_filter=task_id)
    return env, train_dataset, val_dataset

def make_env_and_datasets(dataset_name, dataset_path, dataset_only=False, cur_env=None):
    """OGBench. With dataset_only=True (shard swaps), reuses cur_env and returns only the datasets."""
    out = ogbench.make_env_and_datasets(
        dataset_name, dataset_path=dataset_path, compact_dataset=True, dataset_only=dataset_only, cur_env=cur_env,
    )
    if dataset_only:
        env, (train_dataset, val_dataset) = None, out
    else:
        env, train_dataset, val_dataset = out

    eps = 1e-5
    train_dataset = Dataset.create(**{**train_dataset, 'actions': np.clip(train_dataset['actions'], -1 + eps, 1 - eps)})
    val_dataset = Dataset.create(**{**val_dataset, 'actions': np.clip(val_dataset['actions'], -1 + eps, 1 - eps)})

    if dataset_only:
        return train_dataset, val_dataset
    env.reset()
    return env, train_dataset, val_dataset
