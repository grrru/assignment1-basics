import numpy as np
import einops

ims = np.random.rand(6, 96, 96, 3)
print(ims.shape, ims.dtype)  # (6, 96, 96, 3) float64
print(einops.rearrange(ims, "b h 아무 문자 -> b 문자 h 아무").shape)  # (6, 3, 96, 96)

# Composition of axes
print(einops.rearrange(ims, "b h w c -> (b h) w c").shape)  # (576, 96, 3)

# Decomposition of axis
print(einops.rearrange(ims, "(b1 b2) h w c -> b1 b2 h w c", b1=2).shape)  # (2, 3, 96, 96, 3)
print(einops.rearrange(ims, "(b1 b2) h w c -> (b1 h) (b2 w) c ", b1=2).shape)  # (192, 288, 3)

# Y = D @ A.T
D = np.random.rand(2, 3, 4)
A = np.random.rand(5, 4)
Y = einops.einsum(
    D, A, "batch_size sequence_size d_in, d_out d_in -> batch_size sequence_size d_out"
).shape  # (2, 3, 5)
Y = einops.einsum(D, A, "... d_in, d_out d_in -> ... d_out")

print(Y.shape)


# Example (einstein_example3): Pixel mixing with einops.rearrange
height = width = 32
channels_last = np.random.rand(64, height, width, 3)  # (batch, height, width, channel)
B = np.random.rand(height * width, height * width)

channels_first = einops.rearrange(channels_last, "b h w c -> b c (h w)")
channels_first_transformed = einops.einsum(
    channels_first, B, "batch_size channel pixel_in, pixel_out pixel_in -> batch_size channel pixel_out"
)
channels_last_transformed = einops.rearrange(
    channels_first_transformed, "batch channel (height width) -> batch height width channel", height=height, width=width
)

print(channels_last_transformed.shape)
