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

    return torch.mean(input=entropies)


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=[0.9, 0.95], eps=1e-8, weight_decay=0.01) -> None:

        defaults = {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay}
        super().__init__(params, defaults)

    def step(self, closure: Callable | None = None):
        loss = None if closure is None else closure()
        for group in self.param_groups:  # len(param_groups) = 1
            lr = group["lr"]
            betas = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]

            for p in group["params"]:
                if p.grad is None:
                    continue

                state = self.state[p]
                m = state.get("m", 0)  # first moment
                v = state.get("v", 0)  # second moment
                t = state.get("t", 1)  # iteration of number
                grad = p.grad.data
                lr_t = lr * math.sqrt(1 - betas[1] ** t) / (1 - betas[0] ** t)
                p.data = p.data * (1 - lr * weight_decay)
                m = betas[0] * m + (1 - betas[0]) * grad
                v = betas[1] * v + (1 - betas[1]) * grad**2
                p.data = p.data - lr_t * m / (torch.sqrt(v) + eps)

                state["t"] = t + 1
                state["m"] = m
                state["v"] = v

        return loss


if __name__ == "__main__":
    """
    SGD example
    """

    class SGD(torch.optim.Optimizer):
        def __init__(self, params, lr=1e3):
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

    torch.manual_seed(0)
    weights = torch.nn.Parameter(5 * torch.randn((10, 10)))
    opt = SGD([weights], lr=1e3)

    # learning rate가 너무 크면 발산하고 적당히 작은 값을 찾아야 함.
    # 1: 21.7398738861084
    # 1e1: 3.530749559402466
    # 1e2: 2.4356700493370243e-23
    # 1e3: 2.4350125357331907e+18

    for t in range(10):
        opt.zero_grad()  # Reset the gradients for all learnable parameters.
        loss = (weights**2).mean()  # Compute a scalar loss value.
        print(loss.cpu().item())
        loss.backward()  # Run backward pass, which computes gradients.
        opt.step()  # Run optimizer step.
