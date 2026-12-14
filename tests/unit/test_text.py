import subprocess
import sys

HEAVY = ("pandas", "pyarrow", "kaggle")


def test_service_imports_do_not_load_pandas() -> None:
    """O serviço de inferência não pode depender de pandas/pyarrow/kaggle (imagem enxuta)."""
    code = (
        "import sys\n"
        "import triage.api.main, triage.inference.factory, triage.labels, triage.config\n"
        f"loaded = [m for m in {HEAVY!r} if m in sys.modules]\n"
        "assert not loaded, loaded\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )

    assert result.returncode == 0, result.stderr
