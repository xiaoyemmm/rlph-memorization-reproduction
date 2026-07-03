from src.training.metrics import compute_memorization_speed


def test_memorization_speed_returns_none_when_threshold_not_reached():
    speeds = compute_memorization_speed(
        {
            "layer1": [0.10, 0.12, 0.14],
            "layer2": [0.10, 0.16, 0.18],
        },
        threshold=0.15,
    )

    assert speeds["layer1"] is None
    assert speeds["layer2"] == 2
