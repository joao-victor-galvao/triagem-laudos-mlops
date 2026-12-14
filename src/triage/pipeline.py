"""Pipeline de treino por onda: ingestão -> dataset -> validação -> split -> modelos -> registro.

Compõe os passos independentes de :mod:`triage.orchestration.steps` (os mesmos que a DAG do
Airflow executa). Uso::

    python -m triage.pipeline train --wave 1 [--promote] [--no-severity] [--label-noise 0.3]
    python -m triage.pipeline export-onnx [--version <versão do registro>]   # padrão: o campeão

Os logs nunca incluem texto de laudo.
"""

import argparse
import logging
import sys
from collections.abc import Sequence
from typing import Any

from triage.config import LABEL_NOISE_MAX, MAX_WAVE, METADATA_FILENAME, Settings, get_settings
from triage.orchestration import steps

logger = logging.getLogger("triage.pipeline")


def run_training(
    wave: int,
    *,
    promote_champion: bool,
    use_severity: bool,
    label_noise: float = 0.0,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Executa os passos em sequência e devolve os metadados da versão gerada.

    Também exporta o ONNX da versão (e mede a paridade). Sem quality gate: ``promote_champion``
    promove direto (o gate é da DAG).
    """
    settings = settings or get_settings()
    steps.ingest(settings)
    steps.build_and_validate(settings, use_severity=use_severity)
    steps.split(settings)
    trained = steps.train(settings, wave, label_noise=label_noise)
    version = trained["version"]
    steps.evaluate(settings, version)
    steps.export_onnx(settings, version)
    if promote_champion:
        steps.promote(settings, version)
    meta = steps.read_json(settings.registry_dir / version / METADATA_FILENAME)
    return meta


def build_parser() -> argparse.ArgumentParser:
    """Parser do CLI."""
    parser = argparse.ArgumentParser(prog="python -m triage.pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="treina os candidatos para uma onda")
    train.add_argument("--wave", type=int, required=True, choices=range(1, MAX_WAVE + 1))
    train.add_argument("--promote", action="store_true", help="promove a versão a campeã")
    train.add_argument("--no-severity", action="store_true", help="desliga a regra de gravidade")
    train.add_argument(
        "--label-noise",
        type=float,
        default=0.0,
        help=f"fração (0 a {LABEL_NOISE_MAX}) dos rótulos do treino embaralhada; só demonstração",
    )
    export = commands.add_parser(
        "export-onnx", help="exporta o modelo para ONNX e mede a paridade (campeão ou uma versão)"
    )
    export.add_argument(
        "--version", help="versão do registro (padrão: o campeão em models/champion)"
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada do CLI."""
    args = build_parser().parse_args(argv)
    settings = get_settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    if args.command == "export-onnx":
        target = settings.registry_dir / args.version if args.version else settings.champion_path
        result = steps.export_onnx_dir(settings, target, write_training_report=False)
        return 0 if result["parity"]["passed"] else 1
    run_training(
        args.wave,
        promote_champion=args.promote,
        use_severity=not args.no_severity,
        label_noise=args.label_noise,
        settings=settings,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
