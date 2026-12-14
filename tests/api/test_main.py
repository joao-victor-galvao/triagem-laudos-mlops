import importlib

from fastapi import FastAPI


def test_main_builds_app_from_settings() -> None:
    module = importlib.import_module("triage.api.main")

    assert isinstance(module.app, FastAPI)
    assert module.app.title.startswith("Triagem")
