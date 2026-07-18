from .trainer import relative_loss_update


def main():
    relative, plateau, count = relative_loss_update(None, 10.0, 0, 0.05)
    assert relative is None and not plateau and count == 0

    relative, plateau, count = relative_loss_update(10.0, 9.0, 0, 0.05)
    assert abs(relative - 0.10) < 1e-12 and not plateau and count == 0

    relative, plateau, count = relative_loss_update(9.0, 8.64, 0, 0.05)
    assert abs(relative - 0.04) < 1e-12 and plateau and count == 1

    relative, plateau, count = relative_loss_update(8.64, 8.70, 1, 0.05)
    assert relative < 0 and plateau and count == 2
    print("PASS: relative loss decrease below 5% triggers the plateau counter")


if __name__ == "__main__":
    main()
