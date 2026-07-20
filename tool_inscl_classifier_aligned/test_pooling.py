import torch

from .model import pool_last_nonpad


def main():
    hidden = torch.tensor(
        [
            [[1.0, 1.0], [2.0, 2.0], [3.0, 3.0], [4.0, 4.0]],
            [[5.0, 5.0], [6.0, 6.0], [99.0, 99.0], [100.0, 100.0]],
        ]
    )
    mask = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    pooled = pool_last_nonpad(hidden, mask)
    expected = torch.tensor([[4.0, 4.0], [6.0, 6.0]])
    if not torch.equal(pooled, expected):
        raise AssertionError(f"last-nonpad pooling mismatch: {pooled} != {expected}")

    single = pool_last_nonpad(hidden[1:2, :2], torch.ones(1, 2, dtype=torch.long))
    if not torch.equal(single, pooled[1:2]):
        raise AssertionError("Pooling changed when the same query was evaluated alone")

    try:
        pool_last_nonpad(hidden[:1], torch.tensor([[0, 1, 1, 1]]))
    except RuntimeError as error:
        if "right-padded" not in str(error):
            raise
    else:
        raise AssertionError("Left-padded input was not rejected")

    print("PASS: last-nonpad pooling ignores padded positions and is batch invariant")


if __name__ == "__main__":
    main()
