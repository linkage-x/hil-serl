from typing import Dict, Iterable, Optional, Tuple

import flax
import flax.linen as nn
import jax
import jax.numpy as jnp
from einops import rearrange, repeat


class EncodingWrapper(nn.Module):
    """
    Encodes observations into a single flat encoding, adding additional
    functionality for adding proprioception and stopping the gradient.

    Args:
        encoder: The encoder network.
        use_proprio: Whether to concatenate proprioception (after encoding).
    """

    encoder: nn.Module
    use_proprio: bool
    proprio_latent_dim: int = 64
    enable_stacking: bool = False
    image_keys: Iterable[str] = ("image",)

    @nn.compact
    def __call__(
        self,
        observations: Dict[str, jnp.ndarray],
        train=False,
        stop_gradient=False,
        is_encoded=False,
    ) -> jnp.ndarray:
        # encode images with encoder
        encoded = []
        for image_key in self.image_keys:
            image = jnp.asarray(observations[image_key])
            encoder_module = self.encoder[image_key]
            has_pretrained = hasattr(encoder_module, "pretrained_encoder") and (
                encoder_module.pretrained_encoder is not None
            )

            # For pretrained encoders, keep RGB channels intact and encode each frame separately.
            if (
                not is_encoded
                and self.enable_stacking
                and has_pretrained
                and image.ndim in (4, 5)
            ):
                if image.ndim == 4:
                    # Treat temporal axis as batch for encoding
                    encoded_frames = encoder_module(image, train=train, encode=True)
                    encoded_frames = jnp.reshape(encoded_frames, (encoded_frames.shape[0], -1))
                    image = jnp.reshape(encoded_frames, (-1,))
                else:
                    batch_size, stack_len = image.shape[:2]
                    flat_frames = rearrange(image, "B T H W C -> (B T) H W C")
                    encoded_frames = encoder_module(flat_frames, train=train, encode=True)
                    encoded_frames = jnp.reshape(encoded_frames, (batch_size, stack_len, -1))
                    image = jnp.reshape(encoded_frames, (batch_size, -1))
            else:
                if not is_encoded and self.enable_stacking:
                    # Combine stacking and channels into a single dimension for non-pretrained encoders
                    if len(image.shape) == 4:
                        image = rearrange(image, "T H W C -> H W (T C)")
                    if len(image.shape) == 5:
                        image = rearrange(image, "B T H W C -> B H W (T C)")

                image = encoder_module(image, train=train, encode=not is_encoded)

            if stop_gradient:
                image = jax.lax.stop_gradient(image)

            encoded.append(image)

        encoded = jnp.concatenate(encoded, axis=-1)

        if self.use_proprio:
            # project state to embeddings as well
            state = observations["state"]
            if self.enable_stacking:
                # Combine stacking and channels into a single dimension
                if len(state.shape) == 2:
                    state = rearrange(state, "T C -> (T C)")
                    encoded = encoded.reshape(-1)
                if len(state.shape) == 3:
                    state = rearrange(state, "B T C -> B (T C)")
            state = nn.Dense(
                self.proprio_latent_dim, kernel_init=nn.initializers.xavier_uniform()
            )(state)
            state = nn.LayerNorm()(state)
            state = nn.tanh(state)
            encoded = jnp.concatenate([encoded, state], axis=-1)

        return encoded
