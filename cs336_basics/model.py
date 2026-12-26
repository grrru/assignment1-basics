import math

import einops
import torch
import torch.nn as nn


class Linear(nn.Module):
    """
    Problem (linear): Implementing the linear module (1 point)
    """

    def __init__(
        self, in_features: int, out_features: int, device: torch.device | None = None, dtype: torch.dtype | None = None
    ):
        """
        Args:
            in_features: final dimension of the input
            out_features: final dimension of the output
            device: Device to store the parameters on
            dtype: Data type of the parameters
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_features, in_features, dtype=dtype, device=device))
        std = math.sqrt(2 / (out_features + in_features))
        nn.init.trunc_normal_(tensor=self.weight, mean=0, std=std, a=-3 * std, b=3 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transformation to the input.
        """
        return x @ self.weight.T


class Embedding(nn.Module):
    """
    Problem (embedding): Implement the embedding module (1 point)
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Args:
            num_embeddings: Size of the vocabulary
            embedding_dim: Dimension of the embedding vectors
            device: Device to store the parameters on
            dtype: Data type of the parameters
        """
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, dtype=dtype, device=device))
        nn.init.trunc_normal_(self.weight, 0, 1, -3, 3)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Lookup the embedding vectors for the given token IDs.
        """
        return self.weight[token_ids]


class RMSNorm(nn.Module):
    """
    Problem (rmsnorm): Root Mean Square Layer Normalization (1 point)
    """

    def __init__(
        self, d_model: int, eps: float = 1e-5, device: torch.device | None = None, dtype: torch.dtype | None = None
    ):
        """
        Args:
            d_model: Hidden dimension of the model
            eps: Epsilon value for numerical stability
            device: Device to store the parameters on
            dtype: Data type of the parameters
        """
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, dtype=dtype, device=device))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (batch_size, sequence_length, d_model) and return a tensor of the same shape.
        """
        in_dtype = x.dtype
        x = x.to(torch.float32)
        ms = einops.reduce(x**2, "... d -> ... 1", "mean")
        x_normed = x * torch.rsqrt(ms + self.eps) * self.weight
        return x_normed.to(in_dtype)


class SwiGLU(nn.Module):
    """
    Problem (positionwise_feedforward): Implement the position-wise feed-forward network (2 points)
    Deliverable: Implement the SwiGLU feed-forward network, composed of a SiLU activation function and a GLU.
    """

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = Linear(d_model, d_ff)
        self.w2 = Linear(d_ff, d_model)
        self.w3 = Linear(d_model, d_ff)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        silu_w1_forward = swish(self.w1.forward(x))
        w3_forward = self.w3.forward(x)
        return self.w2.forward(silu_w1_forward * w3_forward)


def swish(x: torch.Tensor) -> torch.Tensor:
    return x * torch.sigmoid(x)


class RotaryPositionalEmbedding(nn.Module):
    """
    Problem (rope): Implement RoPE (2 points)
    Deliverable: Implement a class RotaryPositionalEmbedding that applies RoPE to the input tensor.
    """

    def __init__(self, theta: float, d_k: int, max_seq_len: int, device: torch.device | None = None):
        """
        theta: Θ value for the RoPE
        d_k: dimension of query and key vectors
        max_seq_len: Maximum sequence length that will be input
        device: Device to store the buffer on
        """
        super().__init__()
        self.theta = theta

        pos = torch.arange(0, max_seq_len, 1, device=device)
        freq = 1 / (theta ** (torch.arange(0, d_k - 1, 2, dtype=torch.float32, device=device) / d_k))

        angle = torch.outer(pos, freq)

        self.register_buffer(name="cos", tensor=torch.cos(angle), persistent=False)
        self.register_buffer(name="sin", tensor=torch.sin(angle), persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor of shape (..., seq_len, d_k) and return a tensor of the same shape.
        You should assume that the token positions are a tensor of shape (..., seq_len) specifying the token positions
        of x along the sequence dimension.
        """
        c = self.cos[token_positions]
        s = self.sin[token_positions]

        x_div = einops.rearrange(x, "... (d two) -> ... d two", two=2)
        a = x_div[..., 0]
        b = x_div[..., 1]

        a_rot = a * c - b * s
        b_rot = a * s + b * c

        res = torch.stack((a_rot, b_rot), dim=-1)

        return einops.rearrange(res, "... d two -> ... (d two)", two=2)


def softmax(x: torch.Tensor, dim: int) -> torch.Tensor:
    max_val, _ = torch.max(x, dim=dim, keepdim=True)
    x_stability = torch.exp(x - max_val)
    x_sum = torch.sum(x_stability, dim=dim, keepdim=True)

    return x_stability / x_sum


def scaled_dot_product_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor, mask: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Args:
        Q: (batch_size, ..., seq_len, d_k) float tensor
        K: (batch_size, ..., seq_len, d_k) float tensor
        V: (batch_size, ..., seq_len, d_v) float tensor
        mask: (seq_len, seq_len) bool tensor
    Return:
        (batch_size, ..., seq_len, d_v)
    """

    K_T = einops.rearrange(K, "... seq_len d_k -> ... d_k seq_len")
    d_k = Q.size(dim=-1)
    pre_softmax = (Q @ K_T) / math.sqrt(d_k)
    if mask is not None:
        pre_softmax = torch.where(mask, pre_softmax, float("-inf"))

    softmaxd = softmax(pre_softmax, -1)

    return softmaxd @ V


class MultiHeadAttention(nn.Module):
    def __init__(
        self,
        d_model: int,
        num_heads: int,
        theta: float | None = None,
        max_seq_len: int | None = None,
        device: torch.device | None = None,
    ):
        """
        Args:
            d_model: Dimensionality of the Transformer block inputs.
            num_heads: Number of heads to use in multi-head self-attention.
        """
        super().__init__()

        self.d_model = d_model
        self.num_heads = num_heads

        self.q_proj = Linear(in_features=d_model, out_features=d_model, device=device)
        self.k_proj = Linear(in_features=d_model, out_features=d_model, device=device)
        self.v_proj = Linear(in_features=d_model, out_features=d_model, device=device)
        self.o_proj = Linear(in_features=d_model, out_features=d_model, device=device)

        self.rope = None
        if theta is not None and max_seq_len is not None:
            self.rope = RotaryPositionalEmbedding(theta, d_model // num_heads, max_seq_len)

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        Q = einops.rearrange(
            self.q_proj.forward(x), "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads
        )
        K = einops.rearrange(
            self.k_proj.forward(x), "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads
        )
        V = einops.rearrange(
            self.v_proj.forward(x), "... seq_len (num_heads d_v) -> ... num_heads seq_len d_v", num_heads=self.num_heads
        )

        d_k = Q.size(dim=-1)
        seq_len = Q.size(dim=-2)
        mask = torch.tril(torch.ones((seq_len, seq_len), device=x.device)).bool()

        if self.rope is not None and token_positions is not None:
            Q = self.rope.forward(Q, token_positions)
            K = self.rope.forward(K, token_positions)

        att = scaled_dot_product_attention(Q, K, V, mask)
        att = einops.rearrange(
            att, "... num_heads seq_len d_v -> ... seq_len (num_heads d_v)", num_heads=self.num_heads
        )

        return self.o_proj.forward(att)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, max_seq_len: int, theta: float) -> None:
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_ff = d_ff
        self.max_seq_len = max_seq_len
        self.theta = theta

        self.rms_norm_1 = RMSNorm(d_model=d_model)
        self.rms_norm_2 = RMSNorm(d_model=d_model)
        self.mha = MultiHeadAttention(d_model=d_model, num_heads=num_heads, theta=theta, max_seq_len=max_seq_len)
        self.swiglu = SwiGLU(d_model=d_model, d_ff=d_ff)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor | None = None) -> torch.Tensor:
        norm1 = self.rms_norm_1.forward(x)

        if token_positions is None:
            seq_len = x.shape[-2]
            token_positions = [i for i in range(seq_len)]

        self_attn = self.mha.forward(x=norm1, token_positions=token_positions) + x

        norm2 = self.rms_norm_2.forward(self_attn)

        return self.swiglu.forward(norm2) + self_attn


class TransformerLM(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        context_length: int,
        d_model: int,
        num_layers: int,
        num_heads: int,
        d_ff: int,
        rope_theta: float,
    ) -> None:
        super().__init__()

        self.token_embeddings = Embedding(num_embeddings=vocab_size, embedding_dim=d_model)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model, num_heads=num_heads, d_ff=d_ff, max_seq_len=context_length, theta=rope_theta
                )
                for _ in range(num_layers)
            ]
        )
        self.ln_final = RMSNorm(d_model=d_model)
        self.lm_head = Linear(in_features=d_model, out_features=vocab_size)

    def forward(self, in_indicies: torch.Tensor) -> torch.Tensor:
        x = self.token_embeddings.forward(in_indicies)

        for tb in self.layers:
            x = tb(x)

        x = self.ln_final(x)
        return self.lm_head.forward(x)
