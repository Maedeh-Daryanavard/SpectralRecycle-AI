
"""Unit tests for the lightweight RGB U-Net."""

import torch
import torch.nn as nn

from src.rgb_unet import (
    LightweightUNet,
    count_parameters
)


def test_model_output_shape():

    model = LightweightUNet(
        in_channels=3,
        num_classes=7,
        base_channels=16
    )

    model.eval()

    inputs = torch.rand(
        2, 3, 64, 64
    )

    with torch.inference_mode():

        outputs = model(inputs)

    assert outputs.shape == (2, 7, 64, 64)


def test_model_parameter_count():

    model = LightweightUNet(
        in_channels=3,
        num_classes=7,
        base_channels=16
    )

    assert count_parameters(model) == 482839


def test_model_outputs_are_finite():

    model = LightweightUNet()

    model.eval()

    with torch.inference_mode():

        outputs = model(
            torch.rand(1, 3, 64, 64)
        )

    assert torch.isfinite(outputs).all()


def test_prediction_label_range():

    model = LightweightUNet()

    model.eval()

    with torch.inference_mode():

        outputs = model(
            torch.rand(1, 3, 64, 64)
        )

    prediction = outputs.argmax(dim=1)

    assert prediction.min().item() >= 0

    assert prediction.max().item() <= 6


def test_model_backward_pass():

    model = LightweightUNet()

    inputs = torch.rand(
        2, 3, 32, 32
    )

    targets = torch.randint(
        0, 7,
        (2, 32, 32)
    )

    criterion = nn.CrossEntropyLoss()

    outputs = model(inputs)

    loss = criterion(
        outputs,
        targets
    )

    loss.backward()

    assert torch.isfinite(loss)

    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.requires_grad
    ]

    assert all(
        gradient is not None
        for gradient in gradients
    )

    assert all(
        torch.isfinite(gradient).all()
        for gradient in gradients
    )
