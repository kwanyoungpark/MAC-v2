from typing import Any, Sequence

import flax.linen as nn
import jax.numpy as jnp

def default_init(scale=1.0):
    return nn.initializers.variance_scaling(scale, 'fan_avg', 'uniform')

class MLP(nn.Module):

    hidden_dims: Sequence[int]
    activations: Any = nn.gelu
    activate_final: bool = False
    kernel_init: Any = default_init()
    layer_norm: bool = False
    final_kernel_init: Any = None
    dtype: Any = jnp.float32
    param_dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x):
        x = x.astype(self.dtype)
        n = len(self.hidden_dims)
        for i, size in enumerate(self.hidden_dims):
            is_last = (i == n - 1)
            ki = self.final_kernel_init if (is_last and self.final_kernel_init is not None) else self.kernel_init
            x = nn.Dense(size, kernel_init=ki, dtype=self.dtype, param_dtype=self.param_dtype)(x)
            if i + 1 < n or self.activate_final:
                x = self.activations(x)
                if self.layer_norm:
                    x = nn.LayerNorm(dtype=self.dtype, param_dtype=jnp.float32)(x)
        return x

class Value(nn.Module):
    """MLP head on (latent[, action]). output_dim=None returns a scalar per input."""

    hidden_dims: Sequence[int]
    output_dim: int = None
    final_kernel_init: Any = None

    def setup(self):
        output_dim = self.output_dim if self.output_dim is not None else 1
        extra_kw = {}
        if self.final_kernel_init is not None:
            extra_kw['final_kernel_init'] = self.final_kernel_init
        self.value_net = MLP((*self.hidden_dims, output_dim), activate_final=False, layer_norm=True, **extra_kw)

    def __call__(self, observations, actions=None):
        inputs = observations if actions is None else jnp.concatenate([observations, actions], axis=-1)
        v = self.value_net(inputs)
        if self.output_dim is None:
            v = v.squeeze(-1)
        return v

class ActorVectorField(nn.Module):

    hidden_dims: Sequence[int]
    action_dim: int

    def setup(self) -> None:
        self.mlp = MLP((*self.hidden_dims, self.action_dim), activate_final=False, layer_norm=True)

    def __call__(self, observations, actions, times):
        return self.mlp(jnp.concatenate([observations, actions, times], axis=-1))
