import gymnasium
import numpy as np
from PIL import Image

class MMBench2GymEnv(gymnasium.Env):
    metadata = {'render_modes': ['rgb_array']}

    def __init__(self, task, img_size=64, seed=0):
        from third_party.mmbench2.src.env_wrapper import _EnvCfg
        from third_party.mmbench2.src.envs import make_env
        cfg = _EnvCfg(task, img_size=224, seed=seed)
        self._env = make_env(cfg)
        self._native_adim = int(np.prod(self._env.action_space.shape))
        self._img_size = int(img_size)
        self._last_rgb224 = None
        self.task = task
        self.max_episode_steps = cfg.episode_length
        self.action_space = gymnasium.spaces.Box(-1.0, 1.0, (16,), np.float32)
        self.observation_space = gymnasium.spaces.Box(0, 255, (self._img_size, self._img_size, 3), np.uint8)

    def _obs(self, o):
        rgb = o['rgb'] if isinstance(o, dict) else o
        rgb = np.asarray(rgb)
        if rgb.ndim == 3 and rgb.shape[0] == 3:
            rgb = rgb.transpose(1, 2, 0)
        self._last_rgb224 = rgb.astype(np.uint8)
        if rgb.shape[0] != self._img_size:
            rgb = np.asarray(Image.fromarray(rgb.astype(np.uint8)).resize(
                (self._img_size, self._img_size), Image.BILINEAR))
        return rgb.astype(np.uint8)

    def reset(self, seed=None, options=None):
        r = self._env.reset()
        obs, info = r if isinstance(r, tuple) else (r, {})
        return self._obs(obs), dict(info or {})

    def step(self, action):
        a = np.asarray(action, np.float32).reshape(-1)[: self._native_adim]
        obs, rew, terminated, truncated, info = self._env.step(a)
        return self._obs(obs), float(rew), bool(terminated), bool(truncated), dict(info or {})

    def render(self):
        return self._last_rgb224

    def close(self):
        try:
            self._env.close()
        except Exception:
            pass

def mmbench2_make_env_and_datasets(task, img_size=64, partition='all',
                                   data_dir='/path/to/scratch/dataset/MMBench2',
                                   seed=0):
    from envs.mmbench2_data import load_mmbench2_dataset
    train, val = load_mmbench2_dataset(task, partition=partition, data_dir=data_dir, img_size=img_size)
    env = MMBench2GymEnv(task, img_size=img_size, seed=seed)
    return env, train, val
