from __future__ import annotations

from dataclasses import dataclass

import numpy as np

@dataclass
class CamParams:
    K: np.ndarray
    R: np.ndarray
    t: np.ndarray
    img_h: int
    img_w: int

_SUITE_CONFIG = {
    'ogbench_cube':   {'eef_site': 'ur5e/robotiq/pinch', 'camera': 'front'},
    'ogbench_puzzle': {'eef_site': 'ur5e/robotiq/pinch', 'camera': 'front'},
    'ogbench_scene':  {'eef_site': 'ur5e/robotiq/pinch', 'camera': 'front'},
    'ogbench_antmaze': {'body': 'torso', 'camera': 'back', 'vis_repeat': 12},
}

def _suite_from_task(task: str) -> str | None:
    t = task.lower()
    if 'cube' in t:
        return 'ogbench_cube'
    if 'puzzle' in t:
        return 'ogbench_puzzle'
    if 'scene' in t:
        return 'ogbench_scene'
    if 'antmaze' in t or 'maze' in t:
        return 'ogbench_antmaze'
    return None

def _unwrap_to_mujoco(env):
    e = env
    seen = set()
    while True:
        if id(e) in seen:
            break
        seen.add(id(e))
        if hasattr(e, 'model') and hasattr(e, 'data'):
            return e
        if hasattr(e, '_env'):
            e = e._env
            continue
        if hasattr(e, 'env'):
            e = e.env
            continue
        if hasattr(e, 'unwrapped') and e.unwrapped is not e:
            e = e.unwrapped
            continue
        break
    raise RuntimeError(
        f'Could not locate a MuJoCo-backed env under wrapper {type(env).__name__}.'
    )

def _camera_params(model, data, cam_name: str, img_h: int, img_w: int) -> CamParams:
    import mujoco
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, cam_name)
    if cam_id < 0:
        raise ValueError(f'Camera {cam_name!r} not found in this MuJoCo model.')
    fovy = model.cam(cam_id).fovy[0]
    fy = 0.5 * img_h / np.tan(np.deg2rad(fovy) / 2.0)
    fx = fy
    cx, cy = img_w / 2.0, img_h / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)

    cam_xpos = np.array(data.cam(cam_id).xpos, dtype=np.float64)
    cam_xmat = np.array(data.cam(cam_id).xmat, dtype=np.float64).reshape(3, 3)
    R_cw = cam_xmat
    flip = np.diag([1.0, -1.0, -1.0])
    R_wc = flip @ R_cw.T
    t_wc = -R_wc @ cam_xpos
    return CamParams(K=K, R=R_wc, t=t_wc, img_h=img_h, img_w=img_w)

def world_to_pixel(cam: CamParams, world_pts: np.ndarray) -> np.ndarray:
    world_pts = np.asarray(world_pts, dtype=np.float64).reshape(-1, 3)
    cam_pts = (cam.R @ world_pts.T + cam.t[:, None]).T
    z = cam_pts[:, 2]
    valid = z > 1e-6
    pix = np.full((world_pts.shape[0], 2), np.nan, dtype=np.float64)
    if valid.any():
        x = cam_pts[valid, 0] / z[valid]
        y = cam_pts[valid, 1] / z[valid]
        u = cam.K[0, 0] * x + cam.K[0, 2]
        v = cam.K[1, 1] * y + cam.K[1, 2]
        pix[valid, 0] = u
        pix[valid, 1] = v
    return pix

class CandidateRollout:

    def __init__(self, env, task: str, img_size: int):
        import mujoco
        self._mujoco = mujoco
        self._inner = _unwrap_to_mujoco(env)
        self._env = env
        self._model = self._inner.model
        self._data = self._inner.data
        self._counter_refs = []
        seen = set()
        e = env
        counter_names = ('_elapsed_steps', '_step', '_step_count')
        while True:
            if id(e) in seen:
                break
            seen.add(id(e))
            for name in counter_names:
                if hasattr(e, name):
                    v = getattr(e, name)
                    if isinstance(v, int) or v is None:
                        self._counter_refs.append((e, name))
            advanced = False
            for next_attr in ('_env', 'env'):
                if hasattr(e, next_attr):
                    nxt = getattr(e, next_attr)
                    if nxt is not e:
                        e = nxt
                        advanced = True
                        break
            if not advanced:
                break
        suite = _suite_from_task(task)
        if suite is None or suite not in _SUITE_CONFIG:
            raise NotImplementedError(
                f'CandidateRollout: unsupported task {task!r}. Add an entry '
                f'to _SUITE_CONFIG in sim_utils.py.'
            )
        cfg = _SUITE_CONFIG[suite]
        cam = cfg['camera']
        ob_type = getattr(self._env.unwrapped, '_ob_type', 'states')
        if ob_type == 'pixels':
            pcam = f'{cam}_pixels'
            if mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_CAMERA, pcam) >= 0:
                cam = pcam
        self._cam_name = cam
        self._vis_repeat = int(cfg.get('vis_repeat', 1))
        if 'eef_site' in cfg:
            self._track_kind = 'site'
            tid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_SITE, cfg['eef_site'])
            if tid < 0:
                raise RuntimeError(f"tracked site {cfg['eef_site']!r} not in this env.")
        else:
            self._track_kind = 'body'
            tid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, cfg['body'])
            if tid < 0:
                raise RuntimeError(f"tracked body {cfg['body']!r} not in this env.")
        self._track_id = tid
        self._img_size = int(img_size)

    _PYSIDE_STATE_ATTRS = (
        '_cur_button_states',
        '_prev_button_states',
        '_target_button_states',
        '_success',
    )

    def _pyside_snapshot(self):
        u = self._env.unwrapped
        out = {}
        for a in self._PYSIDE_STATE_ATTRS:
            if hasattr(u, a):
                v = getattr(u, a)
                out[a] = v.copy() if hasattr(v, 'copy') else v
        return out

    def _pyside_restore(self, py_state: dict):
        u = self._env.unwrapped
        for a, v in py_state.items():
            cur = getattr(u, a)
            if hasattr(cur, '__setitem__') and hasattr(v, '__len__') and not isinstance(cur, (bool, int, float)):
                cur[:] = v
            else:
                setattr(u, a, v)

    def snapshot(self) -> dict:
        return {
            'qpos': self._data.qpos.copy(),
            'qvel': self._data.qvel.copy(),
            'act':  self._data.act.copy() if self._data.act.size else None,
            'time': float(self._data.time),
            'counters': [(obj, attr, getattr(obj, attr)) for obj, attr in self._counter_refs],
            'pyside': self._pyside_snapshot(),
        }

    def restore(self, snap: dict):
        self._data.qpos[:] = snap['qpos']
        self._data.qvel[:] = snap['qvel']
        if snap.get('act') is not None and self._data.act.size:
            self._data.act[:] = snap['act']
        self._data.time = snap['time']
        for obj, attr, value in snap.get('counters', ()):
            setattr(obj, attr, value)
        if 'pyside' in snap:
            self._pyside_restore(snap['pyside'])
        self._mujoco.mj_forward(self._model, self._data)

    def _track_xyz(self) -> np.ndarray:
        if self._track_kind == 'site':
            return np.array(self._data.site(self._track_id).xpos, dtype=np.float64)
        return np.array(self._data.body(self._track_id).xpos, dtype=np.float64)

    def predict(self, sub_actions: np.ndarray) -> np.ndarray:
        sub_actions = np.asarray(sub_actions, dtype=np.float64)
        K = sub_actions.shape[0]
        rep = self._vis_repeat
        snap = self.snapshot()
        positions = np.zeros((K * rep, 3), dtype=np.float64)
        i = 0
        for k in range(K):
            a = sub_actions[k].astype(np.float32)
            for _ in range(rep):
                self._env.step(a)
                positions[i] = self._track_xyz()
                i += 1
        self.restore(snap)
        return positions

    def cam_params(self) -> CamParams:
        return _camera_params(self._model, self._data, self._cam_name, self._img_size, self._img_size)

def overlay_trajectories(
    img: np.ndarray,
    trajectories_px: np.ndarray,
    winner_idx: int,
    winner_color=(0, 255, 0),
    loser_color=(255, 0, 0),
    radius: int = 2,
    line_thickness: int = 1,
) -> np.ndarray:
    try:
        import cv2
    except ImportError:
        cv2 = None
    out = img.copy()
    H, W = out.shape[:2]
    N, K, _ = trajectories_px.shape

    def _draw_traj(idx, color):
        pts = trajectories_px[idx]
        prev = None
        for k in range(K):
            u, v = pts[k]
            if not (np.isfinite(u) and np.isfinite(v)):
                prev = None
                continue
            u_i, v_i = int(round(u)), int(round(v))
            if 0 <= u_i < W and 0 <= v_i < H:
                if cv2 is not None:
                    cv2.circle(out, (u_i, v_i), radius, color, -1)
                    if prev is not None and line_thickness > 0:
                        cv2.line(out, prev, (u_i, v_i), color, line_thickness)
                else:
                    out[max(v_i - radius, 0):min(v_i + radius + 1, H),
                        max(u_i - radius, 0):min(u_i + radius + 1, W)] = color
                prev = (u_i, v_i)
            else:
                prev = None

    for i in range(N):
        if i == winner_idx:
            continue
        _draw_traj(i, loser_color)
    if 0 <= winner_idx < N:
        _draw_traj(winner_idx, winner_color)
    return out
