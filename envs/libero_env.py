import os
import glob
import numpy as np

import gymnasium as gym
from gymnasium import spaces

_SUITE_BDDL = {
    'libero_spatial': 'libero_spatial',
    'libero_10':      'libero_10',
    'libero_object':  'libero_object',
    'libero_goal':    'libero_goal',
}

def _load_init_states(path):
    import torch
    arr = torch.load(path, map_location='cpu', weights_only=False)
    if hasattr(arr, 'numpy'):
        arr = arr.numpy()
    return np.asarray(arr)

class LiberoMultiTaskEnv(gym.Env):

    metadata = {'render_modes': ['rgb_array']}

    def __init__(self, suite='libero_spatial', image_size=128,
                 camera_height=256, camera_width=256, horizon=600,
                 rollout_seed=None, task_id_filter=None):
        super().__init__()
        os.environ.setdefault('MUJOCO_GL', 'egl')
        from libero.libero import get_libero_path
        from libero.libero.envs.env_wrapper import OffScreenRenderEnv

        assert suite in _SUITE_BDDL, f'unknown suite {suite}'
        self.suite = suite
        self.image_size = image_size
        self.camera_height = camera_height
        self.camera_width = camera_width
        self.horizon = horizon
        self._OffScreenRenderEnv = OffScreenRenderEnv

        bddl_root = get_libero_path('bddl_files')
        bddl_dir = os.path.join(bddl_root, _SUITE_BDDL[suite])
        self.bddl_files = sorted(glob.glob(os.path.join(bddl_dir, '*.bddl')))
        assert len(self.bddl_files) == 10, f'expected 10 tasks, got {len(self.bddl_files)}'

        init_root = get_libero_path('init_states')
        init_dir = os.path.join(init_root, _SUITE_BDDL[suite])
        self.init_states = []
        self.task_names = []
        for bddl in self.bddl_files:
            stem = os.path.basename(bddl)[:-len('.bddl')]
            init_path = os.path.join(init_dir, f'{stem}.pruned_init')
            self.init_states.append(_load_init_states(init_path))
            self.task_names.append(stem)

        self.task_id_filter = task_id_filter
        if task_id_filter is not None:
            assert 0 <= task_id_filter < len(self.bddl_files), (
                f'task_id_filter={task_id_filter} out of range [0,{len(self.bddl_files)})')
            self.bddl_files = [self.bddl_files[task_id_filter]]
            self.task_names = [self.task_names[task_id_filter]]
            self.init_states = [self.init_states[task_id_filter]]

        self._envs = [None] * len(self.bddl_files)
        self._cur_task = 0
        self._step_count = 0
        self._rng = np.random.RandomState(rollout_seed)

        self.proprio_dim = 9
        self.observation_space = spaces.Dict({
            'image':       spaces.Box(0, 255, (image_size, image_size, 3), np.uint8),
            'wrist_image': spaces.Box(0, 255, (image_size, image_size, 3), np.uint8),
            'state':       spaces.Box(-np.inf, np.inf, (self.proprio_dim,), np.float32),
            'task_id':     spaces.Box(0, len(self.bddl_files) - 1, (), np.int32),
        })
        self.action_space = spaces.Box(-1.0, 1.0, (7,), np.float32)

    def _get_task_env(self, task_id):
        if self._envs[task_id] is None:
            self._envs[task_id] = self._OffScreenRenderEnv(
                bddl_file_name=self.bddl_files[task_id],
                camera_heights=self.camera_height,
                camera_widths=self.camera_width,
                horizon=self.horizon,
                use_camera_obs=True,
                ignore_done=True,
            )
        return self._envs[task_id]

    def _wrap_obs(self, raw_obs):
        from PIL import Image as _Im
        def _to_arr(img):
            img = img[::-1, ::-1]
            if img.shape[0] != self.image_size:
                img = np.asarray(
                    _Im.fromarray(img).resize((self.image_size, self.image_size),
                                              _Im.BILINEAR),
                    dtype=np.uint8,
                )
            return img
        joint_pos = raw_obs.get('robot0_joint_pos', np.zeros(7, np.float32))
        gripper_qpos = raw_obs.get('robot0_gripper_qpos', np.zeros(2, np.float32))
        state = np.concatenate([joint_pos[:7].astype(np.float32),
                                gripper_qpos[:2].astype(np.float32)])
        return {
            'image':       _to_arr(raw_obs['agentview_image']),
            'wrist_image': _to_arr(raw_obs['robot0_eye_in_hand_image']),
            'state':       state.astype(np.float32),
            'task_id':     np.int32(self._cur_task),
        }

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._rng = np.random.RandomState(seed)
        task_id = (options or {}).get('task_id')
        init_idx = (options or {}).get('init_idx')
        if task_id is None:
            task_id = int(self._rng.randint(len(self.bddl_files)))
        if init_idx is None:
            init_idx = int(self._rng.randint(self.init_states[task_id].shape[0]))
        self._cur_task = task_id
        self._step_count = 0
        env = self._get_task_env(task_id)
        env.reset()
        raw = env.set_init_state(self.init_states[task_id][init_idx])
        for _ in range(5):
            raw, _, _, _ = env.step(np.zeros(7, np.float32))
        return self._wrap_obs(raw), {'task_id': task_id, 'init_idx': init_idx}

    def step(self, action):
        action = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        env = self._envs[self._cur_task]
        raw, reward, done, info = env.step(action)
        self._step_count += 1
        success = bool(env.check_success())
        terminated = success
        truncated = (self._step_count >= self.horizon) and not terminated
        reward = float(success)
        info = dict(info or {})
        info['success'] = success
        info['task_id'] = self._cur_task
        return self._wrap_obs(raw), reward, terminated, truncated, info

    def close(self):
        for env in self._envs:
            if env is not None:
                env.close()
