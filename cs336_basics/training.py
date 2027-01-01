from collections.abc import Callable
import math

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


if __name__ == "__main__":
    """
    SGD example
    """

    class SGD(torch.optim.Optimizer):
        def __init__(self, params, lr=1e-3):
            if lr < 0:
                raise ValueError(f"Invalid learning rate: {lr}")
            defaults = {"lr": lr}
            super().__init__(params, defaults)

        def step(self, closure: Callable | None = None):
            loss = None if closure is None else closure()
            for group in self.param_groups:
                lr = group["lr"]  # Get the learning rate.
                for p in group["params"]:
                    if p.grad is None:
                        continue

                    state = self.state[p]  # Get state associated with p.
                    t = state.get("t", 0)  # Get iteration number from the state, or 0.
                    grad = p.grad.data  # Get the gradient of loss with respect to p.
                    p.data -= lr / math.sqrt(t + 1) * grad  # Update weight tensor in-place.
                    state["t"] = t + 1  # Increment iteration number.

            return loss

    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=1)

    for t in range(100):
        opt.zero_grad()  # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean()  # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward()  # Run backward pass, which computes gradients.
        opt.step()  # Run optimizer step.
