import torch
import torch.nn as nn
import torch.nn.functional as F

from .model import expand_linear_classifier


def main():
    old = nn.Linear(4, 3, bias=True, dtype=torch.float32)
    with torch.no_grad():
        old.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4))
        old.bias.copy_(torch.arange(3, dtype=torch.float32))
    old_weight = old.weight.detach().clone()
    old_bias = old.bias.detach().clone()
    unified, expansion = expand_linear_classifier(old, 5, seed=42)
    assert expansion == {"old_num_tools": 3, "new_num_tools": 2, "total_num_tools": 5}
    assert torch.equal(unified.weight[:3], old_weight)
    assert torch.equal(unified.bias[:3], old_bias)
    assert all(parameter.requires_grad for parameter in unified.parameters())

    optimizer = torch.optim.SGD(unified.parameters(), lr=0.01)
    features = torch.tensor([[1.0, -1.0, 0.5, 0.25], [-0.5, 1.0, 1.5, -1.0]])
    labels = torch.tensor([1, 4])
    before = unified.weight[:3].detach().clone()
    loss = F.cross_entropy(unified(features), labels)
    loss.backward()
    old_grad_norm = float(unified.weight.grad[:3].norm().item())
    if old_grad_norm <= 0:
        raise AssertionError("Historical rows received no gradient")
    optimizer.step()
    if torch.equal(before, unified.weight[:3].detach()):
        raise AssertionError("Historical rows did not update")
    print(
        "PASS: old(3)+new(2) -> one trainable classifier(5); inherited rows receive "
        f"gradient={old_grad_norm:.6f} and update"
    )


if __name__ == "__main__":
    main()

