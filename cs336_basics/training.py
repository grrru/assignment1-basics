import torch


def cross_entropy(inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """
    loss = -log(확률) = -log( exp(z) / S) = -(log(exp(z)) - log(S)) = -z + log(S)
    """

    inputs = inputs - torch.max(input=inputs, dim=-1, keepdim=True).values
    t = torch.gather(inputs, -1, targets.unsqueeze(-1))  # (batch,) -> (batch, 1)

    all = torch.log(torch.sum(torch.exp(inputs), dim=-1, keepdim=True))

    entropies = -t + all

    return torch.mean(input=entropies, dim=0)
