from typing import Any, Sequence

import flax.linen as nn
import jax.numpy as jnp

from utils.networks import MLP

def _rms_norm(x, dtype=jnp.float32):
    return nn.RMSNorm(epsilon=1e-4, dtype=dtype, param_dtype=jnp.float32)(x)

class ConvEncoder(nn.Module):

    depths: Sequence[int] = (32, 48, 64, 64)
    kernel_size: int = 5
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        leading = x.shape[:-3]
        x = x.reshape(-1, *x.shape[-3:])
        if x.dtype == jnp.uint8:
            x = x.astype(jnp.float32) / 255.0
        x = x - 0.5
        x = x.astype(self.dtype)
        for ch in self.depths:
            x = nn.Conv(ch, (self.kernel_size, self.kernel_size), strides=1, padding='SAME',
                        dtype=self.dtype, param_dtype=jnp.float32)(x)
            x = nn.max_pool(x, window_shape=(2, 2), strides=(2, 2))
            x = _rms_norm(x, dtype=self.dtype)
            x = nn.silu(x)
        x = x.reshape(x.shape[0], -1)
        return x.reshape(*leading, x.shape[-1])

class MLPDynamics(nn.Module):

    hidden_dims: Sequence[int] = (1024, 1024, 1024, 1024)
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, state, action):
        x = jnp.concatenate([state, action], axis=-1).astype(self.dtype)
        for h in self.hidden_dims:
            x = nn.Dense(h, dtype=self.dtype, param_dtype=jnp.float32)(x)
            x = _rms_norm(x, dtype=self.dtype)
            x = nn.silu(x)
        out = nn.Dense(state.shape[-1], dtype=self.dtype, param_dtype=jnp.float32)(x)
        return state.astype(self.dtype) + out

class ResnetStack(nn.Module):
    num_features: int
    num_blocks: int
    max_pooling: bool = True

    @nn.compact
    def __call__(self, x):
        initializer = nn.initializers.xavier_uniform()
        conv_out = nn.Conv(
            features=self.num_features, kernel_size=(3, 3), strides=1,
            kernel_init=initializer, padding='SAME',
        )(x)
        if self.max_pooling:
            conv_out = nn.max_pool(
                conv_out, window_shape=(3, 3), padding='SAME', strides=(2, 2),
            )
        for _ in range(self.num_blocks):
            block_input = conv_out
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features, kernel_size=(3, 3), strides=1,
                padding='SAME', kernel_init=initializer,
            )(conv_out)
            conv_out = nn.relu(conv_out)
            conv_out = nn.Conv(
                features=self.num_features, kernel_size=(3, 3), strides=1,
                padding='SAME', kernel_init=initializer,
            )(conv_out)
            conv_out = conv_out + block_input
        return conv_out

class ImpalaEncoder(nn.Module):
    stack_sizes: Sequence[int] = (16, 32, 32)
    num_blocks: int = 1
    mlp_hidden_dims: Sequence[int] = (512,)

    def setup(self):
        self.stack_blocks = [
            ResnetStack(num_features=self.stack_sizes[i], num_blocks=self.num_blocks)
            for i in range(len(self.stack_sizes))
        ]

    @nn.compact
    def __call__(self, x):
        leading = x.shape[:-3]
        x = x.reshape(-1, *x.shape[-3:])
        if x.dtype == jnp.uint8:
            x = x.astype(jnp.float32) / 255.0
        conv_out = x
        for blk in self.stack_blocks:
            conv_out = blk(conv_out)
        conv_out = nn.relu(conv_out)
        out = conv_out.reshape(conv_out.shape[0], -1)
        out = MLP(self.mlp_hidden_dims, activate_final=True)(out)
        return out.reshape(*leading, out.shape[-1])

class MLPEncoder(nn.Module):

    hidden_dims: Sequence[int] = (512, 512)
    latent_dim: int = 512
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        for h in self.hidden_dims:
            x = nn.Dense(h, dtype=self.dtype, param_dtype=jnp.float32)(x)
            x = _rms_norm(x, dtype=self.dtype)
            x = nn.silu(x)
        return nn.Dense(self.latent_dim, dtype=self.dtype, param_dtype=jnp.float32)(x)

def _gn(c, num_groups=None):
    if num_groups is None:
        num_groups = max(1, c // 16)
    return nn.GroupNorm(num_groups=num_groups, epsilon=1e-5)

class BasicBlock(nn.Module):
    out_channels: int
    stride: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        in_channels = x.shape[-1]
        kw = dict(use_bias=False, dtype=self.dtype, param_dtype=jnp.float32)
        h = nn.Conv(self.out_channels, (3, 3), strides=(self.stride, self.stride), padding=1, **kw)(x)
        h = _gn(self.out_channels)(h)
        h = nn.relu(h)
        h = nn.Conv(self.out_channels, (3, 3), strides=(1, 1), padding=1, **kw)(h)
        h = _gn(self.out_channels)(h)
        if self.stride != 1 or in_channels != self.out_channels:
            shortcut = nn.Conv(self.out_channels, (1, 1),
                               strides=(self.stride, self.stride), **kw)(x)
            shortcut = _gn(self.out_channels)(shortcut)
        else:
            shortcut = x
        return nn.relu(h + shortcut)

class ResNet18GN(nn.Module):
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        x = nn.Conv(64, (7, 7), strides=(2, 2), padding=3, use_bias=False,
                    dtype=self.dtype, param_dtype=jnp.float32)(x)
        x = _gn(64, num_groups=4)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding='SAME')
        for channels, stride in zip([64, 128, 256, 512], [1, 2, 2, 2]):
            x = BasicBlock(channels, stride=stride, dtype=self.dtype)(x)
            x = BasicBlock(channels, stride=1, dtype=self.dtype)(x)
        return jnp.mean(x, axis=(-3, -2))

class Bottleneck(nn.Module):
    mid_channels: int
    stride: int = 1
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        out_channels = self.mid_channels * 4
        kw = dict(use_bias=False, dtype=self.dtype, param_dtype=jnp.float32)
        h = nn.Conv(self.mid_channels, (1, 1), name='conv1', **kw)(x)
        h = _gn(self.mid_channels)(h)
        h = nn.relu(h)
        h = nn.Conv(self.mid_channels, (3, 3), strides=(self.stride, self.stride),
                    padding=1, name='conv2', **kw)(h)
        h = _gn(self.mid_channels)(h)
        h = nn.relu(h)
        h = nn.Conv(out_channels, (1, 1), name='conv3', **kw)(h)
        h = _gn(out_channels)(h)
        if x.shape[-1] != out_channels or self.stride != 1:
            shortcut = nn.Conv(out_channels, (1, 1),
                               strides=(self.stride, self.stride),
                               name='downsample', **kw)(x)
            shortcut = _gn(out_channels)(shortcut)
        else:
            shortcut = x
        return nn.relu(h + shortcut)

class ResNet50GN(nn.Module):
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        x = nn.Conv(64, (7, 7), strides=(2, 2), padding=3, use_bias=False,
                    dtype=self.dtype, param_dtype=jnp.float32,
                    name='stem_conv')(x)
        x = _gn(64, num_groups=4)(x)
        x = nn.relu(x)
        x = nn.max_pool(x, (3, 3), strides=(2, 2), padding='SAME')
        for stage_i, (n_blocks, c_mid) in enumerate(zip([3, 4, 6, 3], [64, 128, 256, 512])):
            for b in range(n_blocks):
                stride = 2 if (b == 0 and stage_i > 0) else 1
                x = Bottleneck(mid_channels=c_mid, stride=stride, dtype=self.dtype,
                               name=f'stage{stage_i+1}_block{b}')(x)
        return jnp.mean(x, axis=(-3, -2))

_IMAGENET_MEAN = jnp.array([0.485, 0.456, 0.406])
_IMAGENET_STD = jnp.array([0.229, 0.224, 0.225])

class ResNet18Encoder(nn.Module):
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        return ResNet18GN(dtype=self.dtype)(x)

class ResNet50Encoder(nn.Module):
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(jnp.float32) / 255.0
        x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
        return ResNet50GN(dtype=self.dtype, name='resnet')(x)

class LiberoEncoder(nn.Module):
    """Agent-view + wrist ResNet-18 features concatenated with proprio."""
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, image, proprio, wrist_image):
        feats = []
        for img, name in ((image, 'resnet_agent'), (wrist_image, 'resnet_wrist')):
            img = (img - _IMAGENET_MEAN) / _IMAGENET_STD
            feats.append(ResNet18GN(dtype=self.dtype, name=name)(img))
        feats.append(proprio.astype(feats[0].dtype))
        return jnp.concatenate(feats, axis=-1).astype(jnp.float32)

class MACv2WorldModel(nn.Module):

    encoder_depths: Sequence[int] = (32, 48, 64, 64)
    encoder_kernel_size: int = 5
    dynamics_hidden_dims: Sequence[int] = (1024, 1024, 1024, 1024)
    dtype: Any = jnp.float32
    encoder_type: str = 'conv'
    mlp_encoder_dims: Sequence[int] = (512, 512)
    mlp_latent_dim: int = 512

    def setup(self):
        if self.encoder_type == 'conv':
            self.encoder = ConvEncoder(
                depths=self.encoder_depths, kernel_size=self.encoder_kernel_size, dtype=self.dtype,
            )
        elif self.encoder_type == 'mlp':
            self.encoder = MLPEncoder(
                hidden_dims=self.mlp_encoder_dims, latent_dim=self.mlp_latent_dim, dtype=self.dtype,
            )
        elif self.encoder_type == 'impala_small':
            self.encoder = ImpalaEncoder(
                stack_sizes=(16, 32, 32), num_blocks=1, mlp_hidden_dims=(512,),
            )
        elif self.encoder_type == 'impala_large':
            self.encoder = ImpalaEncoder(
                stack_sizes=(64, 128, 128), mlp_hidden_dims=(1024,),
            )
        elif self.encoder_type == 'resnet18':
            self.encoder = ResNet18Encoder()
        elif self.encoder_type == 'resnet50':
            self.encoder = ResNet50Encoder()
        elif self.encoder_type == 'libero_resnet18':
            self.encoder = LiberoEncoder(dtype=self.dtype)
        else:
            raise ValueError(f"unknown encoder_type: {self.encoder_type!r}")
        self.dynamics = MLPDynamics(hidden_dims=self.dynamics_hidden_dims, dtype=self.dtype)

    def _encode(self, obs):
        if self.encoder_type == 'libero_resnet18':
            return self.encoder(obs['image'], obs['proprio'], obs['wrist'])
        return self.encoder(obs)

    def __call__(self, obs=None, action=None, state=None, mode='encode'):
        if mode == 'encode':
            return self._encode(obs)
        if mode == 'predict':
            return self.dynamics(state, action)
        if mode == 'init':
            return self.dynamics(self._encode(obs), action)
        raise ValueError(f'unknown mode: {mode}')
