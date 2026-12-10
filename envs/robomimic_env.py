"""Visual robomimic (MH demos): lift / can / square / transport.

Observation: two 84x84 cameras stacked on the channel axis -> (84, 84, 6) uint8.
The offline frames were rendered from the demo sim states (image84_v141.hdf5); the
online env is rebuilt from the same `env_meta`, so eval obs match training obs.
Reward: robosuite sparse 0/1 shifted to -1/0. Success terminates; t >= horizon truncates.
"""

import os

import gymnasium
import numpy as np
from gymnasium import spaces

_SINGLE_ARM_LOW_DIM = ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos', 'object')
_SINGLE_ARM_CAMS = ('agentview', 'robot0_eye_in_hand')
# low_dim keys are only needed to build the env's obs spec. transport is bimanual and
# uses both shoulder cameras instead of front + wrist.
LOW_DIM_KEYS_BY_TASK = {
    'lift': _SINGLE_ARM_LOW_DIM, 'can': _SINGLE_ARM_LOW_DIM, 'square': _SINGLE_ARM_LOW_DIM,
    'transport': ('robot0_eef_pos', 'robot0_eef_quat', 'robot0_gripper_qpos',
                  'robot1_eef_pos', 'robot1_eef_quat', 'robot1_gripper_qpos', 'object'),
}
CAMERA_NAMES_BY_TASK = {
    'lift': _SINGLE_ARM_CAMS, 'can': _SINGLE_ARM_CAMS, 'square': _SINGLE_ARM_CAMS,
    'transport': ('shouldercamera0', 'shouldercamera1'),
}
IMG_SIZE = 84
MAX_EPISODE_LENGTH = {'lift': 300, 'can': 300, 'square': 400, 'transport': 700}
LOWDIM_HDF5 = 'low_dim_v141.hdf5'     # for env_meta
IMAGE_HDF5 = 'image84_v141.hdf5'      # rendered cameras @84x84

def _task_from_env_name(env_name):
    stem = env_name.replace('robomimic-', '').split('-')[0]
    if stem not in MAX_EPISODE_LENGTH:
        raise ValueError(f'unknown robomimic task in env_name={env_name!r}; expected {tuple(MAX_EPISODE_LENGTH)}')
    return stem

def _dataset_path(task, dataset_dir, name):
    return os.path.join(dataset_dir, task, 'mh', name)

def _stub_mujoco_py():
    """robomimic 0.3.0 imports mujoco_py only for `mujoco_py.builder.MujocoException`;
    robosuite 1.4.1 runs on the new mujoco bindings, so a stub module suffices."""
    import sys
    import types
    if 'mujoco_py' in sys.modules:
        return
    stub = types.ModuleType('mujoco_py')
    builder = types.ModuleType('mujoco_py.builder')

    class MujocoException(Exception):
        pass

    builder.MujocoException = MujocoException
    stub.builder = builder
    sys.modules['mujoco_py'] = stub
    sys.modules['mujoco_py.builder'] = builder

def _make_visual_robosuite_env(task, dataset_dir):
    _stub_mujoco_py()
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    cams = CAMERA_NAMES_BY_TASK[task]
    ObsUtils.initialize_obs_modality_mapping_from_dict({
        'low_dim': list(LOW_DIM_KEYS_BY_TASK[task]),
        'rgb': [f'{c}_image' for c in cams],
    })
    path = _dataset_path(task, dataset_dir, LOWDIM_HDF5)
    assert os.path.exists(path), f'robomimic dataset not found: {path}'
    env_meta = FileUtils.get_env_metadata_from_dataset(path)
    ek = env_meta['env_kwargs']
    ek['use_camera_obs'] = True
    ek['camera_names'] = list(cams)
    ek['camera_heights'] = IMG_SIZE
    ek['camera_widths'] = IMG_SIZE
    return EnvUtils.create_env_from_metadata(
        env_meta=env_meta, render=False, render_offscreen=True, use_image_obs=True,
    )

def _stack_cameras(obs_dict, task):
    """Each camera is (3, 84, 84) float32 in [0, 1]; convert to (84, 84, 3) uint8 and stack."""
    imgs = []
    for c in CAMERA_NAMES_BY_TASK[task]:
        a = np.asarray(obs_dict[f'{c}_image'], dtype=np.float32)
        if a.ndim == 3 and a.shape[0] == 3:
            a = np.transpose(a, (1, 2, 0))
        imgs.append(np.clip(np.round(a * 255.0), 0, 255).astype(np.uint8))
    return np.concatenate(imgs, axis=-1)

class RobomimicVisualEnv(gymnasium.Env):
    def __init__(self, task, dataset_dir):
        super().__init__()
        self.task = task
        self._env = _make_visual_robosuite_env(task, dataset_dir)
        self.max_episode_length = MAX_EPISODE_LENGTH[task]
        self._t = 0
        self._last_obs = _stack_cameras(self._env.reset(), self.task)
        self.observation_space = spaces.Box(0, 255, shape=self._last_obs.shape, dtype=np.uint8)
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self._env.action_dimension,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        self._t = 0
        self._last_obs = _stack_cameras(self._env.reset(), self.task)
        return self._last_obs, {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        obs, reward, _done, info = self._env.step(action)
        self._t += 1
        success = float(reward) > 0.0
        info = dict(info or {})
        info['success'] = float(success)
        self._last_obs = _stack_cameras(obs, self.task)
        return self._last_obs, float(reward), bool(success), bool(self._t >= self.max_episode_length), info

    def render(self):
        """Video frame: the cameras side by side."""
        return np.concatenate(np.split(self._last_obs, self._last_obs.shape[-1] // 3, axis=-1), axis=1)

def load_robomimic_visual_dataset(task, dataset_dir, val_every=50, reward_shift=-1.0):
    """Every `val_every`-th demo goes to the val split."""
    import h5py

    path = _dataset_path(task, dataset_dir, IMAGE_HDF5)
    assert os.path.exists(path), f'rendered image dataset not found: {path}'
    cam_keys = [f'{c}_image' for c in CAMERA_NAMES_BY_TASK[task]]
    buf = {True: {k: [] for k in ('obs', 'act', 'rew', 'term')},
           False: {k: [] for k in ('obs', 'act', 'rew', 'term')}}
    with h5py.File(path, 'r') as f:
        demos = list(f['data'].keys())
        demos = [demos[i] for i in np.argsort([int(d[5:]) for d in demos])]
        for di, ep in enumerate(demos):
            g = f[f'data/{ep}']
            obs = np.concatenate([np.asarray(g[f'obs/{k}'], dtype=np.uint8) for k in cam_keys], axis=-1)
            term = np.zeros(len(obs), np.float32)
            term[-1] = 1.0
            b = buf[(di % val_every) != (val_every - 1)]
            b['obs'].append(obs)
            b['act'].append(np.clip(np.asarray(g['actions'], dtype=np.float32), -1 + 1e-5, 1 - 1e-5))
            b['rew'].append(np.asarray(g['rewards'], dtype=np.float32) + reward_shift)
            b['term'].append(term)

    def _cat(b):
        return dict(
            observations=np.concatenate(b['obs'], 0),
            actions=np.concatenate(b['act'], 0),
            rewards=np.concatenate(b['rew'], 0),
            terminals=np.concatenate(b['term'], 0),
        )
    return _cat(buf[True]), _cat(buf[False])

def robomimic_make_env_and_datasets(env_name, dataset_dir):
    task = _task_from_env_name(env_name)
    env = RobomimicVisualEnv(task, dataset_dir)
    train, val = load_robomimic_visual_dataset(task, dataset_dir)
    return env, train, val
