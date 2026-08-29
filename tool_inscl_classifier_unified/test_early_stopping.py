from .trainer import relative_loss_improvement


def main():
    assert relative_loss_improvement(None, 10.0) is None
    assert abs(relative_loss_improvement(10.0, 9.0) - 0.10) < 1e-12
    assert relative_loss_improvement(10.0, 9.60) < 0.05
    assert relative_loss_improvement(10.0, 9.40) > 0.05
    assert relative_loss_improvement(10.0, 10.10) < 0.0
    print("PASS: relative-loss early stopping uses the adjacent epoch decrease")


if __name__ == "__main__":
    main()
