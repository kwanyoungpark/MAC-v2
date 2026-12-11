import copy
from typing import Any
from functools import partial
import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections
import optax
from utils.flax_utils import ModuleDict, TrainState, nonpytree_field
from utils.macv2_wm import MACv2WorldModel
from utils.networks import Value, ActorVectorField
sg = jax.lax.stop_gradient

def random_shift(key, img, pad):
    B, H, W, C = img.shape
    padded = jnp.pad(img, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode='edge')
    offsets = jax.random.randint(key, (B, 2), 0, 2 * pad + 1)

    def crop_one(im, off):
        return jax.lax.dynamic_slice(im, (off[0], off[1], 0), (H, W, C))
    return jax.vmap(crop_one)(padded, offsets)

def symexp(x):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1.0)

def make_twohot_bins(num_bins=255, low=-20.0, high=20.0):
    return symexp(jnp.linspace(low, high, num_bins))

def twohot_encode(target, bins):
    target = jnp.clip(target, bins[0], bins[-1])
    idx_right = jnp.searchsorted(bins, target, side='right')
    idx_right = jnp.clip(idx_right, 1, bins.shape[0] - 1)
    idx_left = idx_right - 1
    bin_left = bins[idx_left]
    bin_right = bins[idx_right]
    w_right = (target - bin_left) / (bin_right - bin_left + 1e-08)
    w_left = 1.0 - w_right
    onehot_left = jax.nn.one_hot(idx_left, num_classes=bins.shape[0])
    onehot_right = jax.nn.one_hot(idx_right, num_classes=bins.shape[0])
    return onehot_left * w_left[..., None] + onehot_right * w_right[..., None]

def twohot_decode(logits, bins):
    probs = jax.nn.softmax(logits, axis=-1)
    return jnp.sum(probs * bins, axis=-1)

def twohot_loss(logits, target, bins):
    twohot_target = twohot_encode(target, bins)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.sum(twohot_target * log_probs, axis=-1)

class MACv2Agent(flax.struct.PyTreeNode):
    rng: Any
    network: Any
    config: Any = nonpytree_field()

    @staticmethod
    def bce_loss(pred_logit, target):
        log_pred = jax.nn.log_sigmoid(pred_logit)
        log_not_pred = jax.nn.log_sigmoid(-pred_logit)
        return -(log_pred * target + log_not_pred * (1 - target))

    def _twohot_bins(self):
        return make_twohot_bins(int(self.config['twohot_num_bins']), float(self.config['twohot_low']), float(self.config['twohot_high']))

    def _decode_v(self, head_out):
        return twohot_decode(head_out, self._twohot_bins())

    def _v_regression_loss(self, head_out, target):
        return twohot_loss(head_out, target, self._twohot_bins())

    def _is_libero(self):
        return self.config['encoder_type'] == 'libero_resnet18'

    def _obs_bundle(self, batch, prefix=''):
        obs = batch[f'{prefix}observations']
        if not self._is_libero():
            return obs
        return {'image': obs, 'proprio': batch[f'{prefix}proprio'], 'wrist': batch[f'{prefix}wrist_observations']}

    def _encode(self, observations, grad_params=None):
        z = self.network.select('world_model')(obs=observations, mode='encode', params=grad_params)
        return z.astype(jnp.float32)

    def dynamics_loss(self, latents, next_latents_sg, batch, grad_params):
        pred_next = self.network.select('world_model')(state=latents, action=batch['actions'], mode='predict', params=grad_params)
        pred_next = pred_next.astype(jnp.float32)
        dyn_loss = ((pred_next - next_latents_sg) ** 2).mean()
        return (dyn_loss, {'dyn_loss': dyn_loss, 'embed_norm': jnp.linalg.norm(latents, axis=-1).mean(), 'pred_norm': jnp.linalg.norm(pred_next, axis=-1).mean()})

    def success_loss(self, batch, latents, grad_params):
        succ_logit = self.network.select('success')(latents, batch['actions'], params=grad_params)
        success = jax.nn.sigmoid(succ_logit)
        success_target = 1.0 - batch['masks']
        success_loss = self.bce_loss(succ_logit, success_target).mean()
        return (success_loss, {'success_loss': success_loss, 'success_mean': success.mean(), 'data_success_mean': success_target.mean()})

    def reward_loss(self, batch, latents, grad_params):
        reward_out = self.network.select('reward')(latents, batch['actions'], params=grad_params)
        target = batch['rewards']
        reward_loss = self._v_regression_loss(reward_out, target).mean()
        reward_scalar = self._decode_v(reward_out)
        return (reward_loss, {'reward_loss': reward_loss, 'reward_mean': reward_scalar.mean(), 'data_reward_mean': target.mean()})

    def bc_actor_loss(self, batch, latents, grad_params, rng):
        batch_size, action_dim = batch['actions'].shape
        rng, x_rng, t_rng = jax.random.split(rng, 3)
        x_0 = jax.random.normal(x_rng, (batch_size, action_dim))
        x_1 = batch['actions']
        t = jax.random.uniform(t_rng, (batch_size, 1))
        x_t = (1 - t) * x_0 + t * x_1
        vel = x_1 - x_0
        pred = self.network.select('actor_flow')(latents, x_t, t, params=grad_params)
        flow_loss = jnp.mean((pred - vel) ** 2)
        return (flow_loss, {'flow_loss': flow_loss, 'actor_loss': flow_loss})

    def imagine(self, init_latents, rng, horizon):

        def step(carry, _):
            lat, rng = carry
            rng, action_rng = jax.random.split(rng)
            action = self._sample_actions(lat, action_rng, mode='train')
            next_lat = self.network.select('world_model')(state=lat, action=action, mode='predict')
            next_lat = next_lat.astype(jnp.float32)
            return ((next_lat, rng), {'latents': lat, 'actions': action, 'next_latents': next_lat})
        _, traj = jax.lax.scan(step, (init_latents, rng), None, length=horizon)
        return traj

    def rollout(self, batch, latents, rng):
        rollout_bs = min(self.config['rollout_batch_size'], latents.shape[0])
        init_lat = sg(latents[:rollout_bs])
        traj = self.imagine(init_lat, rng, self.config['rollout_steps'])
        batch['rollout_latents'] = traj['latents']
        batch['rollout_next_latents'] = traj['next_latents']
        batch['rollout_actions'] = traj['actions']
        success_logit = self.network.select('success')(batch['rollout_latents'], batch['rollout_actions'])
        success = jnp.where(jax.nn.sigmoid(success_logit) > 0.5, 1.0, 0.0)
        reward_out = self.network.select('reward')(batch['rollout_latents'], batch['rollout_actions'])
        batch['rollout_rewards'] = self._decode_v(reward_out)
        batch['rollout_masks'] = 1.0 - success

    def compute_gae(self, batch):
        values = self._decode_v(self.network.select('target_value')(batch['rollout_latents']))
        next_values = self._decode_v(self.network.select('target_value')(batch['rollout_next_latents']))
        rewards_norm = batch['rollout_rewards'] / batch['scale']

        def scan_fn(lastgaelam, inputs):
            discount = self.config['discount'] ** self.config['action_chunking']
            reward, mask, value, next_value = inputs
            delta = reward + mask * discount * next_value - value
            advantage = delta + mask * discount * self.config['lam'] * lastgaelam
            return (advantage, advantage)
        zeros = jnp.zeros(batch['rollout_rewards'].shape[1])
        _, advs = jax.lax.scan(scan_fn, zeros, (rewards_norm, batch['rollout_masks'], values, next_values), reverse=True)
        returns = values + advs
        batch['rollout_returns'] = sg(returns)
        return {'return_mean': returns.mean(), 'return_min': returns.min(), 'return_max': returns.max(), 'return_std': returns.std()}

    def value_loss(self, batch, grad_params):
        v_out = self.network.select('value')(batch['rollout_latents'], params=grad_params)
        value_loss = self._v_regression_loss(v_out, batch['rollout_returns']).mean()
        v_slow = sg(self._decode_v(self.network.select('target_value')(batch['rollout_latents'])))
        value_loss = value_loss + self._v_regression_loss(v_out, v_slow).mean()
        v_scalar = self._decode_v(v_out)
        scale = batch['scale']
        return (value_loss, {'value_loss': value_loss, 'v_mean': v_scalar.mean() * scale, 'v_max': v_scalar.max() * scale, 'v_min': v_scalar.min() * scale})

    def critic_loss(self, batch, grad_params):
        q_out = self.network.select('critic')(batch['rollout_latents'][0], batch['rollout_actions'][0], params=grad_params)
        discount = self.config['discount'] ** self.config['action_chunking']
        next_v = self._decode_v(self.network.select('target_value')(batch['rollout_next_latents'][0]))
        scale = batch['scale']
        target = sg(batch['rollout_rewards'][0] / scale + discount * batch['rollout_masks'][0] * next_v)
        critic_loss = self._v_regression_loss(q_out, target).mean()
        q_scalar = self._decode_v(q_out)
        return (critic_loss, {'critic_loss': critic_loss, 'q_mean': q_scalar.mean() * scale, 'q_max': q_scalar.max() * scale, 'q_min': q_scalar.min() * scale, 'target_mean': target.mean() * scale})

    @jax.jit
    def total_loss(self, batch, grad_params, rng=None):
        losses, info = ({}, {})
        rng = rng if rng is not None else self.rng
        rng, _, bc_rng, ro_rng, _, _, _ = jax.random.split(rng, 7)
        rng, aug_rng, _, _, _ = jax.random.split(rng, 5)
        obs = self._obs_bundle(batch)
        next_obs = self._obs_bundle(batch, prefix='next_')
        pad = self.config['image_aug_pad']
        if self._is_libero():
            rng, wrist_rng, _ = jax.random.split(rng, 3)

            def _shift(b):
                return {**b, 'image': random_shift(aug_rng, b['image'], pad), 'wrist': random_shift(wrist_rng, b['wrist'], pad)}
            obs, next_obs = _shift(obs), _shift(next_obs)
        else:
            obs = random_shift(aug_rng, obs, pad)
            next_obs = random_shift(aug_rng, next_obs, pad)
        latents = self._encode(obs, grad_params=grad_params)
        next_latents_sg = sg(self.network.select('target_world_model')(obs=next_obs, mode='encode').astype(jnp.float32))
        losses['dynamics'], dyn_info = self.dynamics_loss(latents, next_latents_sg, batch, grad_params)
        losses['bc_actor'], bc_info = self.bc_actor_loss(batch, latents, grad_params, bc_rng)
        self.rollout(batch, latents, ro_rng)
        gae_info = self.compute_gae(batch)
        losses['value'], v_info = self.value_loss(batch, grad_params)
        losses['critic'], q_info = self.critic_loss(batch, grad_params)
        losses['success'], s_info = self.success_loss(batch, latents, grad_params)
        losses['reward'], r_info = self.reward_loss(batch, latents, grad_params)
        for prefix, sub_info in (('dynamics', dyn_info), ('bc_actor', bc_info), ('gae', gae_info), ('value', v_info), ('critic', q_info), ('success', s_info), ('reward', r_info)):
            for k, v in sub_info.items():
                info[f'{prefix}/{k}'] = v
        loss = sum(losses.values())
        return (loss, info)

    def target_update(self, network, module_name):
        new_target_params = jax.tree_util.tree_map(lambda p, tp: p * self.config['tau'] + tp * (1 - self.config['tau']), self.network.params[f'modules_{module_name}'], self.network.params[f'modules_target_{module_name}'])
        network.params[f'modules_target_{module_name}'] = new_target_params

    @jax.jit
    def update(self, batch):
        new_rng, rng = jax.random.split(self.rng)

        def loss_fn(grad_params):
            return self.total_loss(batch, grad_params, rng=rng)
        new_network, info = self.network.apply_loss_fn(loss_fn=loss_fn)
        self.target_update(new_network, 'value')
        self.target_update(new_network, 'world_model')
        return (self.replace(network=new_network, rng=new_rng), info)

    @jax.jit
    def compute_metrics(self, batch, rng=None):
        actions, _ = self.sample_actions(self._obs_bundle(batch), seed=rng, mode='train')
        mse = jnp.mean((actions - batch['actions']) ** 2)
        return {'mse': mse}

    @partial(jax.jit, static_argnames=['mode', 'return_candidates'])
    def sample_actions(self, observations, seed=None, mode='test', return_candidates=False, proprio=None, wrist_observations=None):
        seed = jax.random.PRNGKey(0) if seed is None else seed
        seed, _ = jax.random.split(seed, 2)
        single = False
        if self._is_libero() and (not isinstance(observations, dict)):
            single = observations.ndim == 3
            if single:
                observations, proprio, wrist_observations = observations[None], proprio[None], wrist_observations[None]
            observations = {'image': observations, 'proprio': proprio, 'wrist': wrist_observations}
        latents = self._encode(observations)
        if return_candidates:
            n_actions, q = self._candidates(latents, seed, mode=mode)
            winner_idx = jnp.argmax(q)
            actions = self._executed(n_actions[winner_idx], mode)
            if single:
                actions = actions[0]
            return (actions, {'candidates': n_actions, 'winner_idx': winner_idx})
        actions = self._executed(self._sample_actions(latents, seed, mode=mode), mode)
        if single:
            actions = actions[0]
        return (actions, {})

    def _executed(self, actions, mode):
        """At test time, only the first action_chunking_test steps of the chunk are executed."""
        if mode != 'test':
            return actions
        env_action_dim = actions.shape[-1] // self.config['action_chunking']
        return actions[..., :env_action_dim * self.config['action_chunking_test']]

    @partial(jax.jit, static_argnames=['mode'])
    def _candidates(self, latents, seed, mode='test'):
        num_samples = self.config['num_samples_train'] if mode == 'train' else self.config['num_samples_test']
        n_latents = jnp.repeat(jnp.expand_dims(latents, 0), num_samples, axis=0)
        n_noises = jax.random.normal(seed, (num_samples, *latents.shape[:-1], self.config['action_dim']))
        n_actions = jnp.clip(self.sample_flow_actions(n_latents, n_noises), -1, 1)
        q = self._decode_v(self.network.select('critic')(n_latents, n_actions))
        return (n_actions, q)

    @partial(jax.jit, static_argnames=['mode'])
    def _sample_actions(self, latents, seed, mode='test'):
        n_actions, q = self._candidates(latents, seed, mode=mode)
        if len(latents.shape) == 2:
            return n_actions[jnp.argmax(q, axis=0), jnp.arange(latents.shape[0])]
        return n_actions[jnp.argmax(q)]

    @jax.jit
    def sample_flow_actions(self, latents, noises):
        actions = noises
        for i in range(self.config['flow_steps']):
            t = jnp.full((*latents.shape[:-1], 1), i / self.config['flow_steps'])
            vels = self.network.select('actor_flow')(latents, actions, t)
            actions = actions + vels / self.config['flow_steps']
        actions = jnp.clip(actions, -1, 1)
        return actions

    @jax.jit
    def compute_value(self, observations):
        latents = self._encode(observations)
        return self._decode_v(self.network.select('value')(latents))

    @classmethod
    def create(cls, seed, example_batch, config):
        rng = jax.random.PRNGKey(seed)
        rng, init_rng = jax.random.split(rng)
        ex_obs = example_batch['observations']
        if config['encoder_type'] == 'libero_resnet18':
            ex_obs = {'image': example_batch['observations'], 'proprio': example_batch['proprio'], 'wrist': example_batch['wrist_observations']}
        ex_actions = example_batch['actions']
        ex_times = ex_actions[..., :1]
        action_dim = ex_actions.shape[-1]
        world_model_def = MACv2WorldModel(encoder_depths=tuple(config['encoder_depths']), encoder_kernel_size=config['encoder_kernel_size'], dynamics_hidden_dims=tuple(config['dynamics_hidden_dims']), dtype=jnp.bfloat16, encoder_type=config['encoder_type'], mlp_encoder_dims=tuple(config['mlp_encoder_dims']), mlp_latent_dim=config['mlp_latent_dim'])
        _enc_params = world_model_def.init(init_rng, obs=ex_obs, mode='encode')['params']
        ex_embed = world_model_def.apply({'params': _enc_params}, obs=ex_obs, mode='encode')
        embed_dim = int(ex_embed.shape[-1])
        ex_latents = jnp.zeros((*ex_actions.shape[:-1], embed_dim))
        num_bins = config['twohot_num_bins']
        zeros_init = nn.initializers.zeros
        value_def = Value(hidden_dims=config['value_hidden_dims'], output_dim=num_bins, final_kernel_init=zeros_init)
        critic_def = Value(hidden_dims=config['dynamics_hidden_dims'], output_dim=num_bins, final_kernel_init=zeros_init)
        success_def = Value(hidden_dims=config['dynamics_hidden_dims'])
        reward_def = Value(hidden_dims=config['dynamics_hidden_dims'], output_dim=num_bins, final_kernel_init=zeros_init)
        actor_flow_def = ActorVectorField(hidden_dims=config['actor_hidden_dims'], action_dim=action_dim)
        network_info = dict(world_model=(world_model_def, dict(obs=ex_obs, action=ex_actions, mode='init')), value=(value_def, (ex_latents,)), critic=(critic_def, (ex_latents, ex_actions)), target_value=(copy.deepcopy(value_def), (ex_latents,)), target_world_model=(copy.deepcopy(world_model_def), dict(obs=ex_obs, action=ex_actions, mode='init')), actor_flow=(actor_flow_def, (ex_latents, ex_actions, ex_times)), success=(success_def, (ex_latents, ex_actions)), reward=(reward_def, (ex_latents, ex_actions)))
        networks = {k: v[0] for k, v in network_info.items()}
        network_args = {k: v[1] for k, v in network_info.items()}
        network_def = ModuleDict(networks)
        network_tx = optax.chain(optax.clip_by_global_norm(config['grad_clip']), optax.adamw(learning_rate=config['lr'], weight_decay=config['weight_decay']))
        network_params = network_def.init(init_rng, **network_args)['params']
        network = TrainState.create(network_def, network_params, tx=network_tx)
        params = network.params
        params['modules_target_value'] = params['modules_value']
        params['modules_target_world_model'] = params['modules_world_model']
        config['action_dim'] = action_dim
        return cls(rng, network=network, config=flax.core.FrozenDict(**config))

def get_config():
    config = ml_collections.ConfigDict(dict(agent_name='macv2', lr=0.0003, weight_decay=0.0001, grad_clip=1.0, batch_size=256, encoder_type='conv', encoder_depths=(32, 48, 64, 64), encoder_kernel_size=5, mlp_encoder_dims=(512, 512), mlp_latent_dim=512, dynamics_hidden_dims=(512, 512, 512, 512), actor_hidden_dims=(512, 512, 512, 512), value_hidden_dims=(512, 512, 512, 512), discount=0.999, tau=0.02, action_dim=ml_collections.config_dict.placeholder(int), rollout_batch_size=256, rollout_steps=10, lam=1.0, flow_steps=5, num_samples_train=8, num_samples_test=32, action_chunking=10, action_chunking_test=10, image_aug_pad=4, twohot_num_bins=255, twohot_low=-5.0, twohot_high=5.0, dataset_class='ACDataset'))
    return config
