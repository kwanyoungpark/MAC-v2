from collections import defaultdict
import jax
import numpy as np
from tqdm import trange
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from io import BytesIO
from PIL import Image

def make_value_plot_video(steps, values, rewards=None, fig_size=(4, 3), dpi=80, frame_skip=5):
    vlo, vhi = (min(values), max(values))
    pad = max((vhi - vlo) * 0.1, 0.001)
    frames = []
    for t in range(1, len(steps) + 1):
        if t % frame_skip != 0 and t != len(steps):
            continue
        fig, ax = plt.subplots(1, 1, figsize=fig_size, dpi=dpi)
        ax.plot(steps[:t], values[:t], 'b-o', markersize=2, linewidth=1, label='V(s)')
        ax.set_xlim(0, max(steps[-1], 1))
        ax.set_ylim(vlo - pad, vhi + pad)
        ax.set_xlabel('Step')
        ax.set_ylabel('V(s)')
        ax.legend(loc='upper left', fontsize=7)
        ax.set_title(f'Step {steps[t - 1]}')
        fig.tight_layout()
        buf = BytesIO()
        fig.savefig(buf, format='png')
        buf.seek(0)
        frame = np.array(Image.open(buf).convert('RGB'))
        frames.append(frame)
        plt.close(fig)
        buf.close()
    return np.array(frames, dtype=np.uint8)

def supply_rng(f, rng=jax.random.PRNGKey(0)):

    def wrapped(*args, **kwargs):
        nonlocal rng
        rng, key = jax.random.split(rng)
        return f(*args, seed=key, **kwargs)
    return wrapped

def flatten(d, parent_key='', sep='.'):
    items = []
    for k, v in d.items():
        new_key = parent_key + sep + k if parent_key else k
        if hasattr(v, 'items'):
            items.extend(flatten(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)

def add_to(dict_of_lists, single_dict):
    for k, v in single_dict.items():
        dict_of_lists[k].append(v)

def evaluate(agent, env, env_name=None, num_eval_episodes=50, num_video_episodes=0, video_frame_skip=3):
    """Video episodes also get a V(s) plot and, when env_name is known, the candidate chunks overlaid on frames."""
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2 ** 32)))
    stats = defaultdict(list)
    renders = []
    value_plot_videos = []
    for i in trange(num_eval_episodes + num_video_episodes):
        should_render = i >= num_eval_episodes
        score = 0.0
        observation, info = env.reset()
        done = False
        step = 0
        render = []
        action_chunks = []
        value_steps = []
        value_values = []
        value_rewards = []
        cand_rollout = None
        latest_overlay = None
        if should_render and env_name is not None:
            try:
                from envs.sim_utils import CandidateRollout
                frame_probe = env.render()
                cand_rollout = CandidateRollout(env, env_name, int(frame_probe.shape[0]))
            except Exception:
                cand_rollout = None
        while not done:
            if len(action_chunks) == 0:
                if cand_rollout is not None:
                    action, action_info = actor_fn(observations=observation, return_candidates=True)
                    try:
                        from envs.sim_utils import world_to_pixel
                        cands = np.asarray(action_info['candidates'])
                        winner_idx = int(np.asarray(action_info['winner_idx']))
                        env_act_dim = env.action_space.shape[-1]
                        N, total = cands.shape
                        cands_kna = cands.reshape(N, total // env_act_dim, env_act_dim)
                        snap = cand_rollout.snapshot()
                        worlds = []
                        for n in range(N):
                            worlds.append(cand_rollout.predict(cands_kna[n]).astype(np.float32))
                            cand_rollout.restore(snap)
                        cam = cand_rollout.cam_params()
                        pix = np.stack([world_to_pixel(cam, w).astype(np.float32) for w in worlds])
                        latest_overlay = {'pixel_coords': pix, 'winner_idx': winner_idx}
                    except Exception:
                        latest_overlay = None
                        cand_rollout = None
                else:
                    action, _ = actor_fn(observations=observation)
                if should_render:
                    value_steps.append(step)
                    value_values.append(float(agent.compute_value(observation)))
                    value_rewards.append(score)
                action = np.clip(np.array(action), -1, 1)
                action_dim = env.action_space.shape[-1]
                action_chunks = [action[j:j + action_dim] for j in range(0, action.shape[-1], action_dim)]
            action = action_chunks.pop(0)
            next_observation, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            score += reward
            step += 1
            if should_render and (step % video_frame_skip == 0 or done):
                frame = env.render().copy()
                if latest_overlay is not None:
                    try:
                        from envs.sim_utils import overlay_trajectories
                        H, W = frame.shape[:2]
                        up = max(1, max(256, max(H, W)) // max(H, W))
                        if up > 1:
                            frame = np.array(Image.fromarray(frame).resize((W * up, H * up), Image.NEAREST), copy=True)
                        frame = overlay_trajectories(frame, latest_overlay['pixel_coords'] * up, latest_overlay['winner_idx'])
                    except Exception:
                        pass
                render.append(frame)
            observation = next_observation.copy()
        if i < num_eval_episodes:
            info_flat = flatten(info)
            env_norm_score = info_flat.pop('score', None)
            add_to(stats, info_flat)
            stats['score'].append(score)
            if env_norm_score is not None:
                stats['normalized_score'].append(env_norm_score)
        else:
            renders.append(np.array(render))
            if len(value_steps) > 0:
                value_plot_videos.append(make_value_plot_video(value_steps, value_values, value_rewards))
    for k, v in stats.items():
        if len(v) > 0 and hasattr(v[0], 'dtype'):
            v = [np.asarray(x).astype(np.float32) for x in v]
        stats[k] = float(np.mean(v))
    return (stats, renders, value_plot_videos)

def libero_evaluate(agent, env, num_eval_episodes=5, num_video_episodes=0, video_frame_skip=3):
    actor_fn = supply_rng(agent.sample_actions, rng=jax.random.PRNGKey(np.random.randint(0, 2 ** 32)))
    num_tasks = len(env.task_names)
    if num_tasks == 1 and num_eval_episodes < 50:
        print(f'[libero] single-task mode: bumping num_eval_episodes {num_eval_episodes} → 50 to match multi-task aggregate budget')
        num_eval_episodes = 50
    stats = defaultdict(list)
    renders = []
    env_action_dim = env.action_space.shape[-1]
    for task_id in trange(num_tasks, desc='libero tasks'):
        task_succ = 0
        task_score = 0.0
        for ep in range(num_eval_episodes + num_video_episodes):
            should_render = ep >= num_eval_episodes
            obs, info = env.reset(options={'task_id': task_id})
            done = False
            ep_succ = False
            score = 0.0
            step = 0
            action_chunks = []
            ep_render = []
            while not done:
                if len(action_chunks) == 0:
                    action, _ = actor_fn(
                        observations=obs['image'].astype(np.float32) / 255.0,
                        proprio=obs['state'].astype(np.float32),
                        wrist_observations=obs['wrist_image'].astype(np.float32) / 255.0,
                        mode='test',
                    )
                    action = np.clip(np.asarray(action), -1.0, 1.0)
                    action_chunks = [action[j:j + env_action_dim] for j in range(0, action.shape[-1], env_action_dim)]
                obs, r, terminated, truncated, info = env.step(action_chunks.pop(0))
                done = terminated or truncated
                score += r
                if bool(info.get('success', False)):
                    ep_succ = True
                if should_render and (step % video_frame_skip == 0 or done):
                    ep_render.append(obs['image'])
                step += 1
            if not should_render:
                task_succ += int(ep_succ)
                task_score += score
            elif len(ep_render) > 0:
                renders.append(np.array(ep_render))
        if num_eval_episodes > 0:
            task_name = env.task_names[task_id]
            task_succ_rate = task_succ / num_eval_episodes
            stats[f'task_{task_id:02d}_{task_name[:40]}/success'].append(task_succ_rate)
            stats['success'].append(task_succ_rate)
            stats['score'].append(task_score / num_eval_episodes)
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    return (out, renders)
