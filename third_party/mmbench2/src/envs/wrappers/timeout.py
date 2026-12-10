import gymnasium as gym


class Timeout(gym.Wrapper):
	"""
	Wrapper for enforcing a time limit on the environment.
	"""

	def __init__(self, env, max_episode_steps):
		super().__init__(env)
		self._max_episode_steps = max_episode_steps
	
	@property
	def max_episode_steps(self):
		return self._max_episode_steps

	def reset(self, **kwargs):
		self._t = 0
		return self.env.reset(**kwargs)

	def step(self, action):
		obs, reward, terminated, truncated, info = self.env.step(action)
		self._t += 1
		truncated = truncated or self._t >= self.max_episode_steps
		info['terminated'] = terminated
		info['truncated'] = truncated
		return obs, reward, terminated, truncated, info

	def render(self, *args, **kwargs):
		return self.env.render(*args, **kwargs)


# Vendored patch: gymnasium 1.x removed Wrapper attribute forwarding; restore
# the 0.29 behavior these envs were written against.
def _fwd_getattr(self, name):
	if name.startswith('_') or name == 'env':
		raise AttributeError(name)
	return getattr(self.env, name)
Timeout.__getattr__ = _fwd_getattr
