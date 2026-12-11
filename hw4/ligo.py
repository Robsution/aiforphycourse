from pathlib import Path
from urllib.request import urlopen

import h5py
import matplotlib.pyplot as plt
import numpy as np
import torch
from numpy.typing import NDArray
from scipy.signal import butter, resample_poly, sosfiltfilt
from torch import nn
from torch.utils.data import DataLoader

HERE = Path(__file__).resolve().parent
FILE_NAME = "H-H1_GWOSC_4KHZ_R1-1126259447-32.hdf5"
URL = "https://gwosc.org/eventapi/json/GWTC-1-confident/GW150914/v3/" + FILE_NAME
WINDOW = 32
LATENT = 8
EVENT_GPS = 1126259462.4
TRAIN_SECONDS = (1, 13)
TEST_SECONDS = (14, 30)


def load_strain() -> tuple[NDArray, int, int]:
    """Read Hanford strain, the sampling rate in Hz, and the GPS start time."""
    path = HERE / "data" / FILE_NAME
    if not path.exists():
        print("Downloading Hanford strain from GWOSC", flush=True)
        path.parent.mkdir(exist_ok=True)
        with urlopen(URL, timeout=45) as response:
            path.write_bytes(response.read())

    with h5py.File(path, "r") as data:
        dataset = data["strain/Strain"]
        strain = dataset[:]
        sample_rate = round(1 / dataset.attrs["Xspacing"])
        gps_start = int(data["meta/GPSstart"][()])
    if not np.isfinite(strain).all():
        raise ValueError("This example needs a stretch of strain with no missing samples.")
    return strain, sample_rate, gps_start


def prepare_strain(strain: NDArray, sample_rate: int) -> tuple[NDArray, NDArray, int]:
    """Filter train and test separately, then scale both using train statistics."""
    if sample_rate != 4096 or len(strain) < TEST_SECONDS[1] * sample_rate:
        raise ValueError("Expected the 4096 Hz Hanford file with at least 30 seconds of strain.")
    bandpass = butter(4, (35, 250), btype="bandpass", fs=sample_rate, output="sos")

    # Seconds since the file starts. The event is about 15.4 s into the file.
    start, end = TRAIN_SECONDS
    train = strain[start * sample_rate:end * sample_rate]
    start, end = TEST_SECONDS
    test = strain[start * sample_rate:end * sample_rate]
    train = resample_poly(sosfiltfilt(bandpass, train), 1, 4)
    test = resample_poly(sosfiltfilt(bandpass, test), 1, 4)

    # Work on values of order one instead of strains of order 10**(-21).
    mean, std = train.mean(), train.std()
    return (train - mean) / std, (test - mean) / std, sample_rate // 4


class KANLayer(nn.Module):
    """Learn a piecewise linear function on each input-to-output edge."""

    def __init__(self, inputs: int, outputs: int) -> None:
        super().__init__()
        knots = torch.linspace(-4, 4, 9)
        self.register_buffer("knots", knots)

        # Start each spline as a straight line with a small random slope.
        slopes = torch.randn(outputs, inputs, 1) / inputs**0.5
        self.coefficients = nn.Parameter(slopes * knots)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the edge splines and sum their values at each output."""
        # Each tent is 1 at its knot and falls to zero one knot away.
        # Between two knots, these are the weights for linear interpolation.
        spacing = self.knots[1] - self.knots[0]
        x = x.clamp(self.knots[0], self.knots[-1])
        tents = (1 - (x.unsqueeze(-1) - self.knots).abs() / spacing).clamp(min=0)
        # Sum over input i and knot k for each batch item b and output o.
        return torch.einsum("bik,oik->bo", tents, self.coefficients)


class KANAutoencoder(nn.Module):
    """Compress 32 strain samples to eight values and reconstruct the window."""

    def __init__(self) -> None:
        super().__init__()
        self.encoder = nn.Sequential(KANLayer(WINDOW, 16), KANLayer(16, LATENT))
        self.decoder = nn.Sequential(KANLayer(LATENT, 16), KANLayer(16, WINDOW))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Send the input through the bottleneck and back to sample space."""
        return self.decoder(self.encoder(x))


def train(train_windows: torch.Tensor, epochs: int = 30) -> tuple[KANAutoencoder, list[float]]:
    """Train the KAN on strain windows and return its loss for each epoch."""
    torch.manual_seed(42)
    model = KANAutoencoder()
    batches = DataLoader(train_windows, batch_size=64, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    mse = nn.MSELoss()
    history = []

    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        for windows in batches:
            # The target is the same strain window as the input.
            optimizer.zero_grad()
            loss = mse(model(windows), windows)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(windows)

        history.append(total_loss / len(train_windows))
        if epoch == 1 or epoch % 5 == 0:
            print(f"Epoch {epoch:2}/{epochs} | training MSE {history[-1]:.5f}", flush=True)

    return model, history


def plot_results(time: NDArray, actual: NDArray, fitted: NDArray, pca: NDArray,
                 history: list[float]) -> None:
    """Save the training curve and strain around the catalog event time."""
    figure, (loss_ax, strain_ax) = plt.subplots(2, 1, figsize=(9, 6.5), layout="constrained")
    loss_ax.plot(range(1, len(history) + 1), history)
    loss_ax.set(xlabel="Epoch", ylabel="Training MSE")
    loss_ax.set_yscale("log")

    close = np.abs(time) <= 0.2
    strain_ax.plot(time[close], actual[close], color="0.25", label="Filtered H1 strain")
    strain_ax.plot(time[close], pca[close], ":", color="tab:blue", label="PCA")
    strain_ax.plot(time[close], fitted[close], "--", color="tab:orange", label="KAN")
    strain_ax.set(xlabel="Seconds from the GW150914 catalog time", ylabel="Scaled strain")
    strain_ax.legend()

    path = HERE / "figures" / "ligo_reconstruction.png"
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=160)
    plt.close(figure)


def run() -> None:
    """Train on pre-event data and compare reconstructions on held-out H1 strain."""
    torch.set_num_threads(2)
    strain, sample_rate, gps_start = load_strain()
    training, test, rate = prepare_strain(strain, sample_rate)
    train_windows = torch.tensor(training, dtype=torch.float32).unfold(0, WINDOW, 8)
    test_windows = torch.tensor(test, dtype=torch.float32).unfold(0, WINDOW, WINDOW)
    print(f"{len(train_windows)} training windows, {len(test_windows)} test windows")
    model, history = train(train_windows)
    model.eval()
    with torch.no_grad():
        reconstructed = model(test_windows).numpy()

    # PCA gets the same eight numbers per window and learns from the same data.
    train_array = train_windows.numpy()
    train_mean = train_array.mean(axis=0)
    _, _, directions = np.linalg.svd(train_array - train_mean, full_matrices=False)
    basis = directions[:LATENT]
    target = test_windows.numpy()
    scores = (target - train_mean) @ basis.T
    pca = scores @ basis + train_mean

    time = (gps_start + TEST_SECONDS[0] - EVENT_GPS) + np.arange(target.size) / rate
    near_event = np.abs(time) <= 0.2
    print("Method | All test MSE | MSE within 0.2 s of event")
    for label, prediction in (("Zero", np.zeros_like(target)), ("PCA", pca), ("KAN", reconstructed)):
        error = (target - prediction).ravel()**2
        print(f"{label:>6} | {error.mean():12.5f} | {error[near_event].mean():.5f}")
    plot_results(time, target.ravel(), reconstructed.ravel(), pca.ravel(), history)


if __name__ == "__main__":
    run()
