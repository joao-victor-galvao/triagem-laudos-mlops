import json
from collections import Counter

import httpx
import pytest

from triage.benchmark import load

TEXTS = [f"laudo sintetico numero {i}" for i in range(20)]


def _plan(count: int = 500, seed: int = 7, batch: float = 0.1, invalid: float = 0.02):
    return load.plan_requests(
        TEXTS, count, batch_fraction=batch, invalid_fraction=invalid, seed=seed
    )


def test_plan_is_deterministic_for_a_seed() -> None:
    assert _plan(seed=7) == _plan(seed=7)
    assert _plan(seed=7) != _plan(seed=8)


def test_plan_fractions_are_respected() -> None:
    kinds = Counter(request.kind for request in _plan(count=5000))

    assert kinds[load.KIND_INVALID] / 5000 == pytest.approx(0.02, abs=0.01)
    assert kinds[load.KIND_BATCH] / 5000 == pytest.approx(0.10, abs=0.02)
    assert kinds[load.KIND_SINGLE] > 4000


def test_plan_shapes() -> None:
    for request in _plan():
        if request.kind == load.KIND_SINGLE:
            assert request.path == "/predict" and request.payload["text"] in TEXTS
        elif request.kind == load.KIND_BATCH:
            low, high = load.LOAD_BATCH_RANGE
            assert request.path == "/predict/batch"
            assert low <= len(request.payload["texts"]) <= high
        else:
            assert (request.path, request.payload) in load.INVALID_PAYLOADS


def test_plan_extremes() -> None:
    assert {r.kind for r in _plan(batch=0.0, invalid=0.0)} == {load.KIND_SINGLE}
    assert {r.kind for r in _plan(batch=0.0, invalid=1.0)} == {load.KIND_INVALID}
    assert {r.kind for r in _plan(batch=1.0, invalid=0.0)} == {load.KIND_BATCH}


def _handler(request: httpx.Request) -> httpx.Response:
    body = json.loads(request.content)
    invalid = body in [payload for _, payload in load.INVALID_PAYLOADS]
    return httpx.Response(422 if invalid else 200, json={})


def test_run_load_counts_statuses_without_network() -> None:
    plan = _plan(count=300)
    client = httpx.Client(base_url="http://api", transport=httpx.MockTransport(_handler))

    summary = load.run_load(client, plan, rps=1e9, concurrency=4)

    expected_invalid = sum(r.kind == load.KIND_INVALID for r in plan)
    assert summary.sent == 300 and len(summary.latencies_ms) == 300
    assert summary.by_status["422"] == expected_invalid
    assert summary.by_status["200"] == 300 - expected_invalid
    assert sum(summary.by_kind.values()) == 300


def test_run_load_paces_requests() -> None:
    now = [0.0]
    waits: list[float] = []

    def sleep(seconds: float) -> None:
        waits.append(seconds)
        now[0] += seconds

    client = httpx.Client(base_url="http://api", transport=httpx.MockTransport(_handler))
    summary = load.run_load(
        client, _plan(count=10), rps=2.0, concurrency=1, clock=lambda: now[0], sleep=sleep
    )

    assert summary.sent == 10
    assert now[0] == pytest.approx(4.5)  # a 10ª requisição sai em 9 / 2 s
    assert all(w == pytest.approx(0.5) for w in waits[:3])


def test_transport_errors_are_counted_not_raised() -> None:
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("sem rede", request=request)

    client = httpx.Client(base_url="http://api", transport=httpx.MockTransport(boom))

    summary = load.run_load(client, _plan(count=5), rps=1e9, concurrency=2)

    assert summary.by_status == {load.TRANSPORT_ERROR: 5} and summary.latencies_ms == []


def test_render_summary_has_status_and_percentiles() -> None:
    summary = load.LoadSummary(sent=3, elapsed_s=1.5, latencies_ms=[1.0, 2.0, 3.0])
    summary.by_status.update({"200": 2, "422": 1})
    summary.by_kind.update({"single": 3})

    text = load.render_summary(summary)

    assert "enviadas: 3" in text and "200=2, 422=1" in text and "p50=2.00" in text
    assert "p95" not in load.render_summary(load.LoadSummary())


def test_main_runs_against_mock_transport(monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    real_client = httpx.Client
    monkeypatch.setattr(
        load.httpx,
        "Client",
        lambda **kwargs: real_client(transport=httpx.MockTransport(_handler), **kwargs),
    )

    code = load.main(["--url", "http://api", "--rps", "1000", "--duration", "0.05"])

    assert code == 0
    assert "enviadas: 50" in capsys.readouterr().out


@pytest.mark.parametrize(
    "argv",
    [
        ["--url", "http://x", "--rps", "0"],
        ["--url", "http://x", "--batch-fraction", "0.8", "--invalid-fraction", "0.5"],
        ["--url", "http://x", "--invalid-fraction", "-0.1"],
    ],
)
def test_main_rejects_bad_arguments(argv: list[str]) -> None:
    with pytest.raises(SystemExit):
        load.main(argv)
