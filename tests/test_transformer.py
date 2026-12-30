"""What is particular to the transformer. ``test_neural.py`` runs it through the
same tests as the other networks."""

import pytest

torch = pytest.importorskip("torch", reason="needs uv run --group neural")

from volforecast import training_cost  # noqa: E402
from volforecast.models.neural import FEATURES, WINDOW, LSTMNetwork  # noqa: E402
from volforecast.models.transformer import TransformerNetwork  # noqa: E402
from volforecast.types import HORIZONS  # noqa: E402

SHAPE = (WINDOW, len(FEATURES), len(HORIZONS))


@pytest.fixture
def network() -> TransformerNetwork:
    """With a random last layer, because an untrained one outputs zero."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        network = TransformerNetwork(*SHAPE)
        torch.nn.init.normal_(network.head.weight)
    return network.eval()


@pytest.fixture
def windows() -> torch.Tensor:
    return torch.randn(4, *SHAPE[:2], generator=torch.Generator().manual_seed(1))


def n_parameters(network) -> int:
    return sum(values.numel() for values in network.parameters())


def test_it_starts_at_the_training_mean(windows):
    assert torch.equal(TransformerNetwork(*SHAPE)(windows), torch.zeros(4, 3))


def test_every_day_of_the_window_counts(network, windows):
    windows.requires_grad_()
    network(windows).sum().backward()
    assert (windows.grad.abs().sum(dim=2) > 0).all()


def test_the_order_of_the_days_counts(network, windows):
    # Swap two days before the last one, which is where the output is read.
    swapped = windows.clone()
    swapped[:, [10, 50]] = windows[:, [50, 10]]
    with torch.no_grad():
        assert not torch.allclose(network(swapped), network(windows), atol=1e-4)
        network.position.zero_()
        torch.testing.assert_close(network(swapped), network(windows))


def test_windows_do_not_affect_each_other(network, windows):
    with torch.no_grad():
        alone = torch.cat([network(window[None]) for window in windows])
        torch.testing.assert_close(network(windows), alone)


def test_its_size_is_close_to_that_of_the_lstm():
    ratio = n_parameters(TransformerNetwork(*SHAPE)) / n_parameters(LSTMNetwork(*SHAPE))
    assert 0.8 < ratio < 1.25


@pytest.mark.parametrize("assets", [[], ["--assets", "2"]])
def test_the_cost_command_lists_every_network(assets, capsys):
    training_cost.main(["--days", "300", "--seeds", "1", *assets])
    first, *lines = capsys.readouterr().out.splitlines()
    assert ("2 assets at once" in first) == bool(assets)
    names = [line.split(":")[0] for line in lines]
    assert names == ["LinearNetwork", "LSTMNetwork", "TransformerNetwork"]
