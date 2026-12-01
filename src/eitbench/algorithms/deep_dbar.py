"""Protocol-trained convolutional postprocessing of t-exp D-bar images."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..viz import rasterize
from .dbar import DBar
from .simulation_training import training_pairs


def residual_unet(torch, channels, generator):
    nn = torch.nn
    functional = nn.functional

    class ResidualUNet(nn.Module):
        def __init__(self):
            super().__init__()
            widths = [
                (channels, 1),
                (channels, channels),
                (2 * channels, channels),
                (2 * channels, 2 * channels),
                (channels, 3 * channels),
                (1, channels),
            ]
            self.kernels = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.randn(
                            out,
                            incoming,
                            3,
                            3,
                            generator=generator,
                            device="cpu",
                            dtype=torch.float32,
                        )
                        * (0.1 if out == 1 else 1)
                        / np.sqrt(9 * incoming)
                    )
                    for out, incoming in widths
                ]
            )

        def forward(self, image):
            first, second, low1, low2, up, output = self.kernels
            skip = functional.gelu(functional.conv2d(image, first, padding=1))
            skip = functional.gelu(functional.conv2d(skip, second, padding=1))
            low = functional.avg_pool2d(skip, 2)
            low = functional.gelu(functional.conv2d(low, low1, padding=1))
            low = functional.gelu(functional.conv2d(low, low2, padding=1))
            low = functional.interpolate(
                low, scale_factor=2, mode="bilinear", align_corners=False
            )
            joined = torch.cat((skip, low), dim=1)
            decoded = functional.gelu(functional.conv2d(joined, up, padding=1))
            return image + functional.conv2d(decoded, output, padding=1)

    return ResidualUNet()


def train(torch, algorithm, inverse, grid):
    p = inverse.parameters
    voltages, contrast = training_pairs(inverse)
    mesh = inverse.forward.mesh
    shape = (p.training_samples, 1, p.image_size, p.image_size)
    inputs = np.empty(shape, dtype=np.float32)
    labels = np.empty(shape, dtype=np.float32)
    for index, (delta, goal) in enumerate(zip(voltages, contrast)):
        field = algorithm.reconstruct(delta * inverse.scale, grid) - 1
        inputs[index, 0] = field.reshape(p.image_size, p.image_size)
        labels[index, 0], _ = rasterize(mesh, goal, size=p.image_size)

    x, y = torch.from_numpy(inputs), torch.from_numpy(labels)
    generator = torch.Generator(device="cpu").manual_seed(p.seed)
    model = residual_unet(torch, p.channels, generator)
    optimizer = torch.optim.Adam(model.parameters(), lr=p.learning_rate)
    with torch.no_grad():
        initial_loss = float((model(x) - y).square().mean())
    for _ in range(inverse.controls.max_iterations):
        for batch in torch.randperm(len(x), generator=generator, device="cpu").split(8):
            inverse.ledger.check()
            optimizer.zero_grad()
            loss = (model(x[batch]) - y[batch]).square().mean()
            loss.backward()
            optimizer.step()
    with torch.no_grad():
        final_loss = float((model(x) - y).square().mean())
    if not np.isfinite(final_loss):
        raise FloatingPointError("nonfinite Deep D-bar training loss")
    inverse.report.update(
        training_epochs=inverse.controls.max_iterations,
        training_initial_mse=initial_loss,
        training_final_mse=final_loss,
    )
    return model


def deep_dbar(inverse):
    try:
        import torch
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "Deep D-bar needs PyTorch. Install eit-benchlab[deep]."
        ) from exc

    p = inverse.parameters
    mesh = inverse.forward.mesh
    size = p.image_size
    lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    x = np.linspace(lo[0], hi[0], size)
    y = np.linspace(hi[1], lo[1], size)
    grid = np.column_stack([axis.ravel() for axis in np.meshgrid(x, y)])
    algorithm = DBar(inverse)
    raw = algorithm.reconstruct(
        inverse.initial.residual * inverse.scale, np.vstack((mesh.nodes, grid))
    )
    baseline = inverse.trial(raw[: inverse.forward.n])
    inverse.accept(inverse.initial)
    inverse.accept(baseline)

    model = train(torch, algorithm, inverse, grid)
    inverse.ledger.check()
    image = (raw[inverse.forward.n :] - 1).reshape(1, 1, size, size)
    tensor = torch.from_numpy(image.astype(np.float32))
    with torch.no_grad():
        correction = (model(tensor) - tensor)[0, 0].numpy()
    interpolate = RegularGridInterpolator(
        (y[::-1], x), correction[::-1], bounds_error=True
    )
    refined = raw[: inverse.forward.n] + interpolate(mesh.nodes[:, ::-1])
    inverse.accept(inverse.trial(refined))
    inverse.metadata.update(
        training_input="t-exp D-bar grids from synthetic voltages",
        cnn_architecture="two-scale residual U-Net",
        torch_version=str(torch.__version__),
    )
    return "completed", "deep_dbar_complete"
