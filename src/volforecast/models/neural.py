"""Neural forecasters: the inputs, the training loop and two baselines.

Every neural model reads the same window of past days and is trained the same
way. Only the network between the window and the forecasts changes, so a
difference between two of them comes from the network. ``LinearNetwork`` and
``LSTMNetwork`` are the baselines of the transformer.

A network outputs the log of the forecast, one value per horizon, so forecasts
are always above zero. It is not trained on the log of variance: the
exponential of the best forecast of a log is below the mean. The loss is QLIKE
on variance itself, which is lowest when the forecast is the conditional mean,
so no correction is needed afterwards.
"""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Protocol

import numpy as np
import pandas as pd
import torch
from torch import nn

from volforecast.targets import forward_mean_variance
from volforecast.types import HORIZONS, check_history

FEATURES = ("log_variance", "scaled_return")
"""What a network sees of each day. See ``daily_features``."""

WINDOW = 66
"""Days a network looks back: three months, three times the lags of HAR."""


@dataclass(frozen=True)
class TrainingSettings:
    """How a network is trained. Fixed before any model saw real prices."""

    validation_share: float = 0.2
    max_epochs: int = 100
    patience: int = 10
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 0.01
    max_gradient_norm: float = 1.0


class NetworkFactory(Protocol):
    """Anything that builds a network, such as the class ``LSTMNetwork``.

    The network maps a tensor of shape (samples, window, features) to one of
    shape (samples, horizons).
    """

    def __call__(self, window: int, n_features: int, n_horizons: int) -> nn.Module: ...


class NeuralForecaster:
    """Forecast variance with any network. Follows ``types.Forecaster``.

    ``fit`` trains twice. The first time it holds out the last days of the
    history and counts the epochs until QLIKE on them stops falling. Then it
    trains a new network for that many epochs on the whole history, because the
    held-out days are the most recent ones and the other models use them.

    The same seed and history give the same forecasts on the same machine.
    """

    def __init__(
        self,
        network: NetworkFactory,
        seed: int = 0,
        features: tuple[str, ...] = FEATURES,
        window: int = WINDOW,
        settings: TrainingSettings | None = None,
    ) -> None:
        self.network = network
        self.seed = seed
        self.features = features
        self.window = window
        self.settings = settings or TrainingSettings()
        self.epochs: int | None = None
        """Epochs used by the last ``fit``."""
        self._fitted: ScaledNetwork | None = None

    def fit(self, history: pd.DataFrame) -> None:
        check_history(history)
        training, validation = hold_out(
            history, self.settings.validation_share, self.window
        )
        with reproducible(self.seed):
            self.epochs = self._count_epochs(training, validation)
        with reproducible(self.seed):
            fitted = self._start(history)
            for _ in self._train(fitted, history, self.epochs):
                pass
        self._fitted = fitted

    def predict(self, history: pd.DataFrame, horizon: int) -> float:
        return self.predict_all(history, (horizon,))[0]

    def predict_all(
        self, history: pd.DataFrame, horizons: Sequence[int]
    ) -> list[float]:
        if self._fitted is None:
            raise RuntimeError("call fit before predict")
        # A trained network draws no random numbers, and fixing the seed is slow.
        with one_thread():
            return self._fitted.forecast(history, horizons)

    def _count_epochs(self, training: pd.DataFrame, validation: pd.DataFrame) -> int:
        """Train on the first days and return the best epoch on the others."""
        fitted = self._start(training)
        windows = fitted.windows(validation)
        targets = window_targets(validation, self.window)
        return best_epoch(
            self._train(fitted, training, self.settings.max_epochs),
            lambda: qlike(fitted.log_forecast(windows), targets),
            self.settings.patience,
        )

    def _start(self, history: pd.DataFrame) -> "ScaledNetwork":
        """An untrained network and the scale of its inputs and outputs."""
        scale = InputScale.measure(history, self.features)
        network = self.network(self.window, len(self.features), len(HORIZONS))
        return ScaledNetwork(network.eval(), scale, self.window)

    def _train(
        self, fitted: "ScaledNetwork", history: pd.DataFrame, epochs: int
    ) -> Iterator[int]:
        """Train in place and yield the number of each finished epoch."""
        windows = fitted.windows(history)
        # The last day has no target for any horizon.
        targets = window_targets(history, self.window)[: -min(HORIZONS)]
        return train(
            fitted.network,
            lambda batch: fitted.log_forecast(windows[batch]),
            targets,
            epochs,
            self.settings,
        )


def train(
    network: nn.Module,
    log_forecast: Callable[[torch.Tensor], torch.Tensor],
    targets: torch.Tensor,
    epochs: int,
    settings: TrainingSettings,
) -> Iterator[int]:
    """Train a network in place and yield the number of each finished epoch.

    ``targets`` has one row per sample. ``log_forecast`` maps the positions of
    some samples to their forecasts, through the network.
    """
    optimiser = torch.optim.AdamW(
        network.parameters(),
        lr=settings.learning_rate,
        weight_decay=settings.weight_decay,
    )
    for epoch in range(1, epochs + 1):
        network.train()
        for batch in torch.randperm(len(targets)).split(settings.batch_size):
            optimiser.zero_grad()
            qlike(log_forecast(batch), targets[batch]).backward()
            nn.utils.clip_grad_norm_(network.parameters(), settings.max_gradient_norm)
            optimiser.step()
        network.eval()
        yield epoch


def best_epoch(
    training: Iterator[int], validation_loss: Callable[[], torch.Tensor], patience: int
) -> int:
    """The epoch with the lowest loss on days the network does not train on.

    It stops the training when ``patience`` epochs in a row have not lowered it.
    """
    lowest, best = np.inf, 1
    for epoch in training:
        with torch.no_grad():
            loss = validation_loss().item()
        if loss < lowest:
            lowest, best = loss, epoch
        elif epoch - best >= patience:
            break
    return best


class LinearNetwork(nn.Module):
    """One linear layer on the whole window."""

    def __init__(self, window: int, n_features: int, n_horizons: int) -> None:
        super().__init__()
        self.head = output_layer(window * n_features, n_horizons)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        return self.head(windows.flatten(start_dim=1))


class LSTMNetwork(nn.Module):
    """One LSTM layer read at its last day."""

    def __init__(
        self, window: int, n_features: int, n_horizons: int, width: int = 32
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(n_features, width, batch_first=True)
        self.head = output_layer(width, n_horizons)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        states, _ = self.lstm(windows)
        return self.head(states[:, -1])


def hold_out(
    history: pd.DataFrame, share: float, window: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split a history into its first days and its last days, for validation.

    No training target overlaps a validation target. The training part ends
    where the held-out days start, so its last ``horizon`` days have no target.
    The validation part starts ``window`` days earlier, but only to fill the
    first window. Its first forecast is made on the last training day.
    """
    n_validation = round(len(history) * share)
    n_training = len(history) - n_validation
    if n_training < window + max(HORIZONS) or n_validation < max(HORIZONS):
        raise ValueError(f"{len(history)} days are too few to train and validate")
    return history.iloc[:n_training], history.iloc[n_training - window :]


def output_layer(n_inputs: int, n_horizons: int) -> nn.Linear:
    """The last layer of every network. It starts at zero.

    An output of zero means the mean variance of the training days, so training
    starts from there instead of from a random forecast.
    """
    layer = nn.Linear(n_inputs, n_horizons)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def daily_features(
    history: pd.DataFrame, names: tuple[str, ...], floor: float
) -> np.ndarray:
    """One row per day and one column per name. Row t uses day t alone.

    - ``log_variance``: the log of the day's variance.
    - ``scaled_return``: log(close / open) over the square root of the day's
      variance. Its sign says which way prices moved. Without the division it
      would mostly repeat the size of the variance.

    ``floor`` replaces lower variances, because zero has no logarithm.
    """
    variance = np.maximum(history["variance"].to_numpy(dtype=float), floor)
    open_, close = (history[name].to_numpy(dtype=float) for name in ("open", "close"))
    columns = {
        "log_variance": np.log(variance),
        "scaled_return": np.log(close / open_) / np.sqrt(variance),
    }
    return np.column_stack([columns[name] for name in names])


@dataclass(frozen=True)
class InputScale:
    """Mean and spread of each feature, and the level of variance.

    They are measured once, on the days used for training, and never again.
    """

    features: tuple[str, ...]
    floor: float
    mean: np.ndarray
    spread: np.ndarray
    log_level: float

    @classmethod
    def measure(cls, training: pd.DataFrame, features: tuple[str, ...]) -> "InputScale":
        variance = training["variance"].to_numpy(dtype=float)
        if not (variance > 0).any():
            raise ValueError("variance is zero on every training day")
        floor = variance[variance > 0].min()
        values = daily_features(training, features, floor)
        spread = values.std(axis=0)
        return cls(
            features=features,
            floor=floor,
            mean=values.mean(axis=0),
            # A feature that never changes carries nothing: leave it near zero.
            # Rounding gives it a spread of about 1e-16, not exactly zero.
            spread=np.where(spread > 1e-8, spread, 1.0),
            log_level=float(np.log(variance.mean())),
        )

    def apply(self, history: pd.DataFrame) -> np.ndarray:
        values = daily_features(history, self.features, self.floor)
        return (values - self.mean) / self.spread


@dataclass(frozen=True)
class ScaledNetwork:
    """A network with the scale of the days it was trained on."""

    network: nn.Module
    scale: InputScale
    window: int

    def windows(self, history: pd.DataFrame) -> torch.Tensor:
        """All windows in a history, by the date of their last day.

        The shape is (days - window + 1, window, features), oldest day first.
        """
        values = self.scale.apply(history)
        views = np.lib.stride_tricks.sliding_window_view(values, self.window, axis=0)
        return torch.tensor(views.transpose(0, 2, 1).copy(), dtype=torch.float32)

    def log_forecast(self, windows: torch.Tensor) -> torch.Tensor:
        return self.scale.log_level + self.network(windows)

    def forecast(self, history: pd.DataFrame, horizons: Sequence[int]) -> list[float]:
        """The forecasts made on the last day of a history, from one pass."""
        for horizon in horizons:
            if horizon not in HORIZONS:
                raise ValueError(f"horizon must be one of {HORIZONS}, got {horizon}")
        if len(history) < self.window:
            raise ValueError(f"predict needs at least {self.window} days")
        recent = check_history(history.iloc[-self.window :])
        with torch.no_grad():
            log_forecast = self.log_forecast(self.windows(recent))[0]
        return [
            float(log_forecast[HORIZONS.index(horizon)].double().exp())
            for horizon in horizons
        ]


def window_targets(history: pd.DataFrame, window: int) -> torch.Tensor:
    """Targets of every window, one column per horizon, missing at the end."""
    columns = [forward_mean_variance(history["variance"], h) for h in HORIZONS]
    values = np.column_stack(columns)[window - 1 :]
    return torch.tensor(values, dtype=torch.float32)


def qlike(log_forecast: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """QLIKE, averaged over the known targets of each horizon, then over horizons.

    This is log(forecast) + target / forecast. It leaves out the terms that
    depend only on the target, which are infinite when the target is zero.
    """
    known = ~target.isnan()
    loss = log_forecast + target.nan_to_num() * torch.exp(-log_forecast)
    per_horizon = (loss * known).sum(dim=0) / known.sum(dim=0).clamp(min=1)
    return per_horizon.mean()


@contextmanager
def reproducible(seed: int) -> Iterator[None]:
    """Fix the seed and use one thread, then restore what the caller had."""
    with torch.random.fork_rng(devices=[]), one_thread():
        torch.manual_seed(seed)
        yield


@contextmanager
def one_thread() -> Iterator[None]:
    """Use one thread, then restore what the caller had.

    The order in which threads add numbers changes the last digits, so a result
    would depend on the machine's cores. One thread is also fast enough here.
    """
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
