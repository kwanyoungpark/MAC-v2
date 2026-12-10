from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from third_party.mmbench2.src.envs import make_env as _make_env

class _EnvCfg:

    def __init__(self, task: str, img_size: int = 224, seed: int = 0):
        self.task = task
        self.obs = 'rgb'
        self.seed = seed
        self.child_env = True
        self.num_envs = 1
        self.save_video = False
        self.rank = 0
        self.render_size = img_size
        self.obs_shape = None
        self.action_dim = None
        self.episode_length = None

    def get(self, key, default=None):
        return getattr(self, key, default)

class EnvCollector:

    def __init__(self, task: str, img_size: int = 224, action_dim: int = 16, seed: int = 0,
                 render_size: int = 224):
        self.task = task
        self.img_size = img_size
        self.action_dim = action_dim

        cfg = _EnvCfg(task, img_size=render_size, seed=seed)
        self.env = _make_env(cfg)
        self._real_action_dim = cfg.action_dim
        self._max_episode_steps = cfg.episode_length

    def _extract_rgb(self, obs) -> np.ndarray:
        if isinstance(obs, dict):
            frame = obs['rgb']
        else:
            frame = obs

        if frame.ndim == 3 and frame.shape[2] == 3:
            frame = np.transpose(frame, (2, 0, 1))

        if frame.dtype != np.uint8:
            if frame.max() <= 1.0:
                frame = (frame * 255).clip(0, 255).astype(np.uint8)
            else:
                frame = frame.clip(0, 255).astype(np.uint8)

        H_in, W_in = frame.shape[-2], frame.shape[-1]
        if H_in != self.img_size or W_in != self.img_size:
            t = torch.from_numpy(frame).unsqueeze(0).float()
            t = F.interpolate(t / 255.0, size=(self.img_size, self.img_size),
                              mode="bilinear", align_corners=False)
            frame = (t.squeeze(0).clamp(0.0, 1.0) * 255.0).to(torch.uint8).numpy()

        return frame

    def close(self):
        if hasattr(self.env, 'close'):
            self.env.close()

    def _pad_action(self, action: np.ndarray) -> np.ndarray:
        if action.shape[0] == self.action_dim:
            return action
        padded = np.zeros(self.action_dim, dtype=np.float32)
        padded[: action.shape[0]] = action
        return padded

def save_raw_format(
    episodes: list,
    out_dir: str,
    task: str,
    max_frames_per_png: int = 4008,
):
    from torchvision.io import write_png

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_frames = []
    all_actions = []
    all_rewards = []
    all_episodes = []
    for ep in episodes:
        N = ep["frames"].shape[0]
        eid = ep["episode_id"]
        act_fwd = ep["actions"]
        act_inc = np.full_like(act_fwd, np.nan)
        act_inc[1:] = act_fwd[:-1]
        all_frames.append(torch.from_numpy(ep["frames"]))
        all_actions.append(torch.from_numpy(act_inc))
        all_rewards.append(torch.from_numpy(ep["rewards"]))
        all_episodes.append(torch.full((N,), eid, dtype=torch.int64))

    all_frames    = torch.cat(all_frames, dim=0)
    all_actions   = torch.cat(all_actions, dim=0)
    all_rewards   = torch.cat(all_rewards, dim=0)
    all_episodes  = torch.cat(all_episodes, dim=0)
    total = all_frames.shape[0]

    H, W = int(all_frames.shape[-2]), int(all_frames.shape[-1])
    if (H, W) != (224, 224):
        raise ValueError(f"raw format expects 224x224 frames, got {H}x{W}")

    demo_path = out_path / f"{task}.pt"
    torch.save({
        "episode":    all_episodes,
        "action":     all_actions,
        "reward":     all_rewards,
        "terminated": torch.zeros(total, dtype=torch.bool),
    }, demo_path)

    n_pngs = 0
    for i, start in enumerate(range(0, total, max_frames_per_png)):
        end = min(start + max_frames_per_png, total)
        chunk = all_frames[start:end]
        N_i = int(chunk.shape[0])
        strip = chunk.permute(1, 2, 0, 3).contiguous().view(3, 224, N_i * 224)
        png_path = out_path / f"{task}-{i}.png"
        write_png(strip, str(png_path))
        n_pngs += 1

    print(f"[save_raw_format] {task}: {total} frames in {n_pngs} PNG strip(s) -> {out_path}")
    print(f"[save_raw_format] {task}: demo -> {demo_path}")

    return {
        "total_frames": total,
        "n_episodes": len(episodes),
        "n_pngs": n_pngs,
        "demo_path": str(demo_path),
        "out_dir": str(out_path),
    }
