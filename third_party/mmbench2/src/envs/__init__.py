import warnings
warnings.filterwarnings('ignore')

import gymnasium as gym

from third_party.mmbench2.src.envs.wrappers.render import Render

def _optional_domain(module_name):
	import importlib
	try:
		mod = importlib.import_module(f'third_party.mmbench2.src.envs.{module_name}')
		return mod.make_env
	except Exception as e:
		def _stub(cfg, _err=str(e), _dom=module_name):
			raise ValueError(f'Unknown task (domain {_dom!r} unavailable: {_err})')
		return _stub

make_dm_control_env = _optional_domain('dmcontrol')
make_maniskill_env = _optional_domain('maniskill')
make_metaworld_env = _optional_domain('metaworld')
make_mujoco_env = _optional_domain('mujoco')
make_box2d_env = _optional_domain('box2d')
make_robodesk_env = _optional_domain('robodesk')
make_ogbench_env = _optional_domain('ogbench')
make_pygame_env = _optional_domain('pygame')
make_atari_env = _optional_domain('atari')

def make_env(cfg):
	getattr(gym.logger, "set_level", lambda *_: None)(40)
	if not cfg.child_env:
		from third_party.mmbench2.src.envs.wrappers.vectorized_multitask import (
			make_vectorized_multitask_env,
		)
		env = make_vectorized_multitask_env(cfg, make_env)
	else:
		env = None
		for fn in [
			make_dm_control_env, make_maniskill_env, make_metaworld_env,
			make_mujoco_env, make_box2d_env, make_robodesk_env,
			make_ogbench_env, make_pygame_env, make_atari_env,
		]:
			try:
				env = fn(cfg)
				break
			except ValueError as e:
				if 'Unknown task' in str(e):
					continue
				else:
					raise e
		if env is None:
			raise ValueError(f'Failed to make environment "{cfg.task}": please verify that dependencies are installed and that the task exists.')
		assert cfg.num_envs == 1 or cfg.get('obs', 'state') == 'state', \
			'Vectorized environments only support state observations.'
		if cfg.save_video and cfg.get('num_demos', 0) > 0:
			env = Render(env, cfg)
		print(f'[Rank {cfg.rank}] Created env for task {cfg.task}')
	try:
		cfg.obs_shape = {k: v.shape for k, v in env.observation_space.spaces.items()}
	except:
		cfg.obs_shape = {cfg.get('obs', 'state'): env.observation_space.shape}
	cfg.action_dim = env.action_space.shape[0]
	_e = env
	while not hasattr(_e, 'max_episode_steps') and hasattr(_e, 'env'):
		_e = _e.env
	cfg.episode_length = _e.max_episode_steps
	return env
