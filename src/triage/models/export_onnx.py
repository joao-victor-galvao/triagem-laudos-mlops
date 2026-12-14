r"""Exportação do pipeline TF-IDF + classificador para ONNX, checagem de paridade e quantização.

Este módulo é do **pipeline** (usa ``skl2onnx`` e ``onnx``, que não vão para a imagem da API); a
inferência em si vive em :mod:`triage.inference.onnx_predictor`.

Três ajustes tornam o grafo equivalente ao scikit-learn (todos medidos pela checagem de paridade):

1. **Limpeza fora do grafo.** ``clean_text`` já põe o texto em minúsculas; por isso o vetorizador
   exportado usa ``lowercase=False`` (o operador ``StringNormalizer`` do ONNX Runtime exige o locale
   ``en_US.UTF-8``, ausente na imagem slim) sem mudar nenhum resultado.
2. **Tokenizador.** O conversor traduz o ``token_pattern`` padrão ``(?u)\b\w\w+\b`` para
   ``[a-zA-Z0-9_]+``, que aceita tokens de 1 caractere (o sklearn exige 2 ou mais). Trocamos por
   :data:`~triage.config.ONNX_TOKEN_EXPRESSION`. A regex do ONNX Runtime é ASCII: letras com acento
   viram separadores (o corpus é inglês e o holdout não tem caractere não-ASCII).
3. **``sublinear_tf``.** O ``skl2onnx`` implementa ``log(1 + tf)`` onde o sklearn calcula
   ``1 + log(tf)`` (só para ``tf > 0``), o que desloca as probabilidades em ~1e-2. Substituímos
   esse trecho do grafo pela fórmula correta.
"""

import copy
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline

from triage.config import (
    DEFAULT_URGENT_THRESHOLD,
    ONNX_INPUT_NAME,
    ONNX_ML_OPSET,
    ONNX_OPSET,
    ONNX_TOKEN_EXPRESSION,
    PARITY_MAX_PROB_DIFF,
    PARITY_MIN_AGREEMENT,
)
from triage.inference.decision import decide
from triage.inference.onnx_predictor import create_session, onnx_probabilities
from triage.text import clean_text

logger = logging.getLogger(__name__)

ML_DOMAIN = "ai.onnx.ml"
DEFAULT_TOKEN_PATTERN = r"(?u)\b\w\w+\b"
SUBLINEAR_ADD_NODE = "Add"
BINARY_INPUTS = 2
QUANTIZED_OPS = frozenset(
    {"MatMulInteger", "DynamicQuantizeLinear", "QLinearMatMul", "ConvInteger"}
)


class OnnxExportError(ValueError):
    """O pipeline não pode ser exportado de forma equivalente ao scikit-learn."""


@dataclass(frozen=True)
class ParityReport:
    """Concordância entre o pipeline scikit-learn e o grafo ONNX num conjunto de textos."""

    n_samples: int
    class_agreement: float
    n_disagreements: int
    max_abs_prob_diff: float
    mean_abs_prob_diff: float
    threshold: float
    min_agreement: float = PARITY_MIN_AGREEMENT
    max_prob_diff: float = PARITY_MAX_PROB_DIFF

    @property
    def passed(self) -> bool:
        """Critério de promoção: concordância de classe e diferença de probabilidade."""
        return (
            self.class_agreement >= self.min_agreement
            and self.max_abs_prob_diff < self.max_prob_diff
        )

    def to_dict(self) -> dict[str, Any]:
        """Versão serializável (vai para o ``metadata.json``)."""
        return {**asdict(self), "passed": self.passed}


def _find_vectorizer(pipeline: Pipeline) -> TfidfVectorizer:
    vectorizers = [step for _, step in pipeline.steps if isinstance(step, TfidfVectorizer)]
    if len(vectorizers) != 1:
        msg = "O pipeline precisa ter exatamente um TfidfVectorizer."
        raise OnnxExportError(msg)
    return vectorizers[0]


def _check_vectorizer(vectorizer: TfidfVectorizer) -> None:
    """Recusa configurações que o grafo não reproduz (em vez de exportar um modelo diferente)."""
    unsupported = {
        "analyzer": vectorizer.analyzer != "word",
        "token_pattern": vectorizer.token_pattern != DEFAULT_TOKEN_PATTERN,
        "tokenizer": vectorizer.tokenizer is not None,
        "preprocessor": vectorizer.preprocessor is not None,
        "stop_words": vectorizer.stop_words is not None,
        "strip_accents": vectorizer.strip_accents is not None,
        "binary": bool(vectorizer.binary),
        "max_features": vectorizer.max_features is not None,
    }
    bad = sorted(name for name, is_bad in unsupported.items() if is_bad)
    if bad:
        msg = f"TfidfVectorizer fora do padrão suportado pela exportação ONNX: {bad}."
        raise OnnxExportError(msg)


def _fix_sublinear_tf(model: onnx.ModelProto) -> None:
    """Troca ``log(tf + 1)`` (``skl2onnx``) por ``1 + log(tf)`` para ``tf > 0`` (scikit-learn)."""
    graph = model.graph
    consumers = {node.input[0]: node for node in graph.node if node.op_type == "Log"}
    add = next(
        (
            n
            for n in graph.node
            if n.op_type == SUBLINEAR_ADD_NODE
            and n.output[0] in consumers
            and len(n.input) == BINARY_INPUTS
        ),
        None,
    )
    if add is None:
        msg = "Trecho sublinear_tf não encontrado no grafo exportado."
        raise OnnxExportError(msg)
    log_node = consumers[add.output[0]]
    tf, target = add.input[0], log_node.output[0]
    zero, one = f"{target}_zero", f"{target}_one"
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.zeros((1,), dtype=np.float32), zero),
            numpy_helper.from_array(np.ones((1,), dtype=np.float32), one),
        ]
    )
    log_tf, log_plus_one, positive = f"{target}_log", f"{target}_log1", f"{target}_positive"
    replacement = [
        helper.make_node("Log", [tf], [log_tf]),
        helper.make_node("Add", [log_tf, one], [log_plus_one]),
        helper.make_node("Greater", [tf, zero], [positive]),
        helper.make_node("Where", [positive, log_plus_one, zero], [target]),
    ]
    position = list(graph.node).index(add)
    kept = [n for n in graph.node if n is not add and n is not log_node]
    del graph.node[:]
    graph.node.extend([*kept[:position], *replacement, *kept[position:]])


def export_to_onnx(pipeline: Pipeline, path: Path, *, target_opset: int = ONNX_OPSET) -> Path:
    """Converte o ``Pipeline`` inteiro (TF-IDF + classificador) e grava em ``path``.

    Entrada: tensor de strings ``[N, 1]`` (``text``), **já limpo** por ``clean_text``. Saída:
    tensor ``probabilities`` ``[N, classes]`` na ordem de ``classes_`` (sem ZipMap).

    Raises:
        OnnxExportError: se o vetorizador não for o padrão suportado ou o conversor falhar.
    """
    exportable = copy.deepcopy(pipeline)
    vectorizer = _find_vectorizer(exportable)
    _check_vectorizer(vectorizer)
    vectorizer.lowercase = False  # a limpeza (e as minúsculas) acontece fora do grafo
    options = {
        id(vectorizer): {"tokenexp": ONNX_TOKEN_EXPRESSION},
        id(exportable.steps[-1][1]): {"zipmap": False},
    }
    try:
        model = convert_sklearn(
            exportable,
            initial_types=[(ONNX_INPUT_NAME, StringTensorType([None, 1]))],
            options=options,
            target_opset={"": target_opset, ML_DOMAIN: ONNX_ML_OPSET},
        )
    except (RuntimeError, NotImplementedError, TypeError, ValueError) as exc:
        msg = f"Falha ao converter o pipeline para ONNX: {exc}"
        raise OnnxExportError(msg) from exc
    if vectorizer.sublinear_tf:
        _fix_sublinear_tf(model)
    onnx.checker.check_model(model)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(model.SerializeToString())
    return path


def check_parity(
    pipeline: Pipeline,
    onnx_path: Path,
    texts: Sequence[str],
    *,
    threshold: float = DEFAULT_URGENT_THRESHOLD,
) -> ParityReport:
    """Compara scikit-learn e ONNX em ``texts`` **brutos** (a limpeza é igual nos dois lados).

    Mede a concordância de **classe depois de ``decide`` com o limiar** e a maior (e a média)
    diferença absoluta entre as probabilidades.
    """
    cleaned = [clean_text(text) for text in texts]
    classes = [str(name) for name in pipeline.classes_]
    expected = np.asarray(pipeline.predict_proba(cleaned), dtype=np.float64)
    actual = onnx_probabilities(create_session(onnx_path), cleaned)
    expected_labels = decide(expected, classes, threshold)
    actual_labels = decide(actual, classes, threshold)
    disagreements = sum(a is not b for a, b in zip(expected_labels, actual_labels, strict=True))
    diff = np.abs(expected - actual)
    return ParityReport(
        n_samples=len(cleaned),
        class_agreement=1.0 - disagreements / len(cleaned),
        n_disagreements=disagreements,
        max_abs_prob_diff=float(diff.max()),
        mean_abs_prob_diff=float(diff.mean()),
        threshold=threshold,
    )


def quantize_dynamic_int8(source: Path, target: Path) -> bool:
    """Quantização dinâmica int8 (experimental). Devolve se **algo** foi de fato quantizado.

    A quantização dinâmica só atua em operadores densos (``MatMul``/``Gemm``/``Conv``). Os
    classificadores lineares e as árvores usam operadores do domínio ``ai.onnx.ml``
    (``LinearClassifier``, ``TreeEnsembleClassifier``), que ela não toca; nesse caso o grafo sai
    idêntico, nenhum arquivo é gravado e o retorno é ``False`` (ganho nulo, sem forçar).
    """
    from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: PLC0415 - opcional

    quantize_dynamic(
        source,
        target,
        weight_type=QuantType.QInt8,
        extra_options={"DefaultTensorType": TensorProto.FLOAT},
    )
    quantized = onnx.load(str(target))
    changed = any(node.op_type in QUANTIZED_OPS for node in quantized.graph.node)
    if not changed:
        target.unlink(missing_ok=True)
        logger.info("Quantização int8: nenhum operador quantizável em %s.", source.name)
    return changed


def onnx_opset(path: Path) -> int:
    """Opset do domínio padrão de um arquivo ONNX."""
    model = onnx.load(str(path))
    return int(next(op.version for op in model.opset_import if op.domain in {"", "ai.onnx"}))


__all__ = [
    "OnnxExportError",
    "ParityReport",
    "check_parity",
    "export_to_onnx",
    "onnx_opset",
    "quantize_dynamic_int8",
]
