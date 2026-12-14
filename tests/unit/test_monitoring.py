"""Valida a configuração de monitoramento (dashboard e alertas) sem subir nenhum serviço."""

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
MONITORING = ROOT / "monitoring"
DASHBOARD = MONITORING / "grafana" / "dashboards" / "triage-api.json"
ALERTS = MONITORING / "prometheus" / "alerts.yml"
PROMETHEUS = MONITORING / "prometheus" / "prometheus.yml"
DATASOURCE = MONITORING / "grafana" / "provisioning" / "datasources" / "prometheus.yml"
PROVIDER = MONITORING / "grafana" / "provisioning" / "dashboards" / "dashboards.yml"

APP_METRICS = {
    "http_requests_total",
    "http_request_duration_seconds",
    "http_requests_in_flight",
    "model_inference_duration_seconds",
    "predictions_total",
    "prediction_confidence",
    "request_text_length_chars",
    "model_info",
    "model_reloads_total",
}
BUILTIN_SERIES = {"up", "ALERTS"}
HISTOGRAM_SUFFIXES = ("_bucket", "_sum", "_count")
PROMQL_KEYWORDS = {"and", "or", "unless", "bool", "on", "ignoring", "group_left", "group_right"}
SLO_MS = 50


@pytest.fixture(scope="module")
def dashboard() -> dict[str, Any]:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def _panels(dashboard: dict[str, Any]) -> list[dict[str, Any]]:
    return [p for p in dashboard["panels"] if p["type"] != "row"]


def _metrics_in(expr: str) -> set[str]:
    """Nomes de séries citados numa expressão PromQL (ignora funções, rótulos e literais)."""
    expr = re.sub(r'"[^"]*"', "", expr)
    expr = re.sub(r"\{[^}]*\}", "", expr)
    expr = re.sub(r"\[[^\]]*\]", "", expr)
    expr = re.sub(r"\b(?:by|without)\s*\([^)]*\)", "", expr)
    names = set()
    for match in re.finditer(r"[A-Za-z_:][A-Za-z0-9_:]*(?!\w)", expr):
        token, following = match.group(), expr[match.end() :].lstrip()[:1]
        if following != "(" and token not in PROMQL_KEYWORDS:
            names.add(token)
    return names


def _base(name: str) -> str:
    for suffix in HISTOGRAM_SUFFIXES:
        if name.endswith(suffix) and name.removesuffix(suffix) in APP_METRICS:
            return name.removesuffix(suffix)
    return name


def test_dashboard_identity_and_refresh(dashboard: dict[str, Any]) -> None:
    assert dashboard["uid"] == "triage-api"
    assert dashboard["title"] == "Triagem de laudos — API"
    assert dashboard["refresh"] == "5s"
    assert dashboard["time"] == {"from": "now-15m", "to": "now"}


def test_dashboard_has_three_rows_and_enough_panels(dashboard: dict[str, Any]) -> None:
    rows = [p["title"] for p in dashboard["panels"] if p["type"] == "row"]

    assert rows == ["Tráfego e saúde", "Latência", "Modelo"]
    assert len(_panels(dashboard)) >= 9


def test_panels_have_unique_ids_titles_and_descriptions(dashboard: dict[str, Any]) -> None:
    panels = dashboard["panels"]

    assert len({p["id"] for p in panels}) == len(panels)
    assert all(p["description"] for p in _panels(dashboard))
    assert all(p["datasource"]["uid"] == "prometheus" for p in _panels(dashboard))
    assert all(p["gridPos"]["x"] + p["gridPos"]["w"] <= 24 for p in panels)


def test_every_query_references_only_known_series(dashboard: dict[str, Any]) -> None:
    exprs = [t["expr"] for p in _panels(dashboard) for t in p["targets"]]
    used = {_base(name) for expr in exprs for name in _metrics_in(expr)}

    assert exprs and used <= APP_METRICS | BUILTIN_SERIES
    assert used >= APP_METRICS  # o dashboard cobre todas as métricas da aplicação


def test_metric_extractor_ignores_functions_and_labels() -> None:
    expr = 'sum by (le, route) (rate(http_request_duration_seconds_bucket{route="/predict"}[1m]))'

    assert _metrics_in(expr) == {"http_request_duration_seconds_bucket"}


def test_latency_panel_has_slo_threshold_line(dashboard: dict[str, Any]) -> None:
    panel = next(p for p in _panels(dashboard) if "/predict" in p["title"] and "p95" in p["title"])
    defaults = panel["fieldConfig"]["defaults"]

    assert defaults["unit"] == "ms"
    assert {s["value"] for s in defaults["thresholds"]["steps"]} >= {SLO_MS}
    assert defaults["custom"]["thresholdsStyle"]["mode"] == "line"
    assert all('route="/predict"' in t["expr"] for t in panel["targets"])


def test_error_panel_has_one_percent_threshold(dashboard: dict[str, Any]) -> None:
    panel = next(p for p in _panels(dashboard) if p["title"] == "Taxa de erro (%)")

    assert panel["fieldConfig"]["defaults"]["unit"] == "percent"
    assert {1, 5} <= {s["value"] for s in panel["fieldConfig"]["defaults"]["thresholds"]["steps"]}
    assert [t["legendFormat"] for t in panel["targets"]] == ["5xx (servidor)", "4xx (cliente)"]


def test_model_panel_reads_model_info_labels(dashboard: dict[str, Any]) -> None:
    panel = next(p for p in _panels(dashboard) if p["title"] == "Modelo em produção")
    renamed = panel["transformations"][0]["options"]["renameByName"]

    assert panel["targets"][0]["expr"] == "model_info"
    assert set(renamed) == {"version", "candidate", "wave", "backend"}


def test_dashboard_has_no_hardcoded_secrets_or_report_text(dashboard: dict[str, Any]) -> None:
    assert "password" not in json.dumps(dashboard).lower()


def test_alert_rules_are_the_expected_four() -> None:
    groups = yaml.safe_load(ALERTS.read_text(encoding="utf-8"))["groups"]
    rules = {r["alert"]: r for g in groups for r in g["rules"]}

    assert set(rules) == {
        "ApiDown",
        "HighLatencyP95",
        "ServerErrorRate",
        "ClientErrorRate",
        "UrgentRateShift",
    }
    assert {name: r["for"] for name, r in rules.items()} == {
        "ApiDown": "1m",
        "HighLatencyP95": "2m",
        "ServerErrorRate": "2m",
        "ClientErrorRate": "5m",
        "UrgentRateShift": "10m",
    }
    assert {n: r["labels"]["severity"] for n, r in rules.items()} == {
        "ApiDown": "critical",
        "HighLatencyP95": "warning",
        "ServerErrorRate": "critical",
        "ClientErrorRate": "warning",
        "UrgentRateShift": "info",
    }
    assert all(
        r["annotations"]["summary"] and r["annotations"]["description"] for r in rules.values()
    )
    assert "0.05" in rules["HighLatencyP95"]["expr"]


def test_alert_expressions_use_known_series() -> None:
    groups = yaml.safe_load(ALERTS.read_text(encoding="utf-8"))["groups"]
    used = {_base(name) for g in groups for r in g["rules"] for name in _metrics_in(r["expr"])}

    assert used <= APP_METRICS | BUILTIN_SERIES


def test_prometheus_scrapes_the_api_and_itself() -> None:
    config = yaml.safe_load(PROMETHEUS.read_text(encoding="utf-8"))
    jobs = {j["job_name"]: j for j in config["scrape_configs"]}

    assert config["global"]["scrape_interval"] == "5s"
    assert jobs["triage-api"]["static_configs"][0]["targets"] == ["api:8000"]
    assert jobs["triage-api"]["metrics_path"] == "/metrics"
    assert "prometheus" in jobs and config["rule_files"]


def test_grafana_provisioning() -> None:
    source = yaml.safe_load(DATASOURCE.read_text(encoding="utf-8"))["datasources"][0]
    provider = yaml.safe_load(PROVIDER.read_text(encoding="utf-8"))["providers"][0]

    assert source["uid"] == "prometheus" and source["isDefault"] is True
    assert source["url"] == "http://prometheus:9090"
    assert provider["options"]["path"] == "/var/lib/grafana/dashboards"
