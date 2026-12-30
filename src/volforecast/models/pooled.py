"""One network trained on every asset of a group at once.

The network, the inputs and the loss are those of ``neural.py``. What changes is
the training set: the windows of all the assets together, so a network sees many
times more days. Each asset keeps its own scale, measured on its own training
days: the mean and spread of its inputs, and its level of variance. The network
learns what the assets share, which is how variance moves around that level. It
is not told which asset a window comes from.
"""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass

import pandas as pd
import torch
from torch import nn

from volforecast.models.neural import (
    FEATURES,
    WINDOW,
    InputScale,
    NetworkFactory,
    ScaledNetwork,
    TrainingSettings,
    best_epoch,
    one_thread,
    qlike,
    reproducible,
    train,
    window_targets,
)
from volforecast.types import HORIZONS, check_history

POOLED_SETTINGS = TrainingSettings(max_epochs=20, patience=3)
"""An epoch over 40 assets has 40 times the steps of one over a single asset, so
fewer are enough. Everything else is as for one asset. Chosen on simulated prices."""


class PooledForecaster:
    """Forecast every asset of a group. Follows ``types.GroupForecaster``.

    ``fit`` trains twice, as ``NeuralForecaster`` does: once without the last days
    to count the epochs, and once on every day. The held-out days start on the
    same date for all assets. Markets move together, so a network that trained on
    a date for one asset has seen part of the answer for the others.

    The same seed and histories give the same forecasts on the same machine.
    """

    def __init__(
        self,
        network: NetworkFactory,
        seed: int = 0,
        features: tuple[str, ...] = FEATURES,
        window: int = WINDOW,
        settings: TrainingSettings = POOLED_SETTINGS,
    ) -> None:
        self.network = network
        self.seed = seed
        self.features = features
        self.window = window
        self.settings = settings
        self.epochs: int | None = None
        """Epochs used by the last ``fit``."""
        self._fitted: dict[str, ScaledNetwork] | None = None

    def fit(self, histories: Mapping[str, pd.DataFrame]) -> None:
        for history in histories.values():
            check_history(history)
        training, validation = hold_out_dates(
            histories, self.settings.validation_share, self.window
        )
        with reproducible(self.seed):
            self.epochs = self._count_epochs(training, validation)
        with reproducible(self.seed):
            fitted = self._start(histories)
            for _ in self._train(fitted, histories, self.epochs):
                pass
        self._fitted = fitted

    def predict(self, asset: str, history: pd.DataFrame, horizon: int) -> float:
        return self.predict_all(asset, history, (horizon,))[0]

    def predict_all(
        self, asset: str, history: pd.DataFrame, horizons: Sequence[int]
    ) -> list[float]:
        if self._fitted is None:
            raise RuntimeError("call fit before predict")
        if asset not in self._fitted:
            raise ValueError(f"the network was fitted without {asset}")
        # A trained network draws no random numbers, and fixing the seed is slow.
        with one_thread():
            return self._fitted[asset].forecast(history, horizons)

    def _count_epochs(
        self,
        training: Mapping[str, pd.DataFrame],
        validation: Mapping[str, pd.DataFrame],
    ) -> int:
        """Train on the first days and return the best epoch on the others."""
        fitted = self._start(training)
        held_out = _Samples.of(fitted, validation)
        return best_epoch(
            self._train(fitted, training, self.settings.max_epochs),
            held_out.mean_loss,
            self.settings.patience,
        )

    def _start(self, histories: Mapping[str, pd.DataFrame]) -> dict[str, ScaledNetwork]:
        """One untrained network, next to the scale of each asset."""
        network = self.network(self.window, len(self.features), len(HORIZONS)).eval()
        return {
            asset: ScaledNetwork(
                network, InputScale.measure(history, self.features), self.window
            )
            for asset, history in histories.items()
        }

    def _train(
        self,
        fitted: Mapping[str, ScaledNetwork],
        histories: Mapping[str, pd.DataFrame],
        epochs: int,
    ) -> Iterator[int]:
        """Train in place and yield the number of each finished epoch."""
        samples = _Samples.of(fitted, histories)
        return train(
            samples.network,
            samples.log_forecast,
            samples.targets,
            epochs,
            self.settings,
        )


@dataclass(frozen=True)
class _Samples:
    """The windows of every asset that have a target, one asset after another."""

    network: nn.Module
    windows: torch.Tensor
    log_levels: torch.Tensor
    targets: torch.Tensor

    @classmethod
    def of(
        cls,
        fitted: Mapping[str, ScaledNetwork],
        histories: Mapping[str, pd.DataFrame],
    ) -> "_Samples":
        windows, log_levels, targets = [], [], []
        for asset, history in histories.items():
            # The last day of an asset has no target for any horizon.
            of_asset = window_targets(history, fitted[asset].window)[: -min(HORIZONS)]
            targets.append(of_asset)
            windows.append(fitted[asset].windows(history)[: len(of_asset)])
            level = fitted[asset].scale.log_level
            log_levels.append(torch.full((len(of_asset), 1), level))
        (network,) = {id(one.network): one.network for one in fitted.values()}.values()
        return cls(
            network, torch.cat(windows), torch.cat(log_levels), torch.cat(targets)
        )

    def log_forecast(self, which: torch.Tensor) -> torch.Tensor:
        return self.log_levels[which] + self.network(self.windows[which])

    def mean_loss(self) -> torch.Tensor:
        # In parts, because attention over every window at once needs gigabytes.
        parts = torch.arange(len(self.targets)).split(1024)
        log_forecast = torch.cat([self.log_forecast(part) for part in parts])
        return qlike(log_forecast, self.targets)


def hold_out_dates(
    histories: Mapping[str, pd.DataFrame], share: float, window: int
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """Split every history on the same date, for validation.

    The last ``share`` of the dates in the group is held out. As in
    ``neural.hold_out``, no training target overlaps a validation target, and
    each validation part starts ``window`` days earlier to fill its first window.
    """
    calendar = pd.DatetimeIndex([])
    for history in histories.values():
        calendar = calendar.union(history.index)
    n_validation = round(len(calendar) * share)
    last_training_date = calendar[-n_validation - 1]
    training, validation = {}, {}
    for asset, history in histories.items():
        n_training = history.index.searchsorted(last_training_date, side="right")
        enough = n_training >= window + max(HORIZONS)
        if not enough or len(history) - n_training < max(HORIZONS):
            raise ValueError(f"{asset} has too few days to train and validate")
        training[asset] = history.iloc[:n_training]
        validation[asset] = history.iloc[n_training - window :]
    return training, validation
