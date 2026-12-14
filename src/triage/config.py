"""Configuração central do projeto: constantes, caminhos e variáveis de ambiente."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SEED = 42
"""Semente global de reprodutibilidade."""

ModelBackend = Literal["sklearn", "onnx"]
"""Backends de inferência suportados."""


class Settings(BaseSettings):
    """Configurações da aplicação.

    Os valores vêm, em ordem de precedência, de: argumentos do construtor, variáveis de ambiente
    com prefixo ``TRIAGE_`` (ex.: ``TRIAGE_SEED``), arquivo ``.env`` e valores padrão.
    Variáveis que já têm nome próprio (``MODEL_BACKEND``, ``LOG_LEVEL``) também são aceitas
    sem prefixo.
    """

    model_config = SettingsConfigDict(
        env_prefix="TRIAGE_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        populate_by_name=True,
    )

    data_dir: Path = Path("data")
    processed_dir: Path = Path("data/processed")
    state_dir: Path = Path("data/state")
    raw_dir: Path = Path("data/raw")
    models_dir: Path = Path("models")
    registry_dir: Path = Path("models/registry")
    champion_path: Path = Path("models/champion")
    reports_dir: Path = Path("reports")
    seed: int = DEFAULT_SEED
    model_backend: ModelBackend = Field(
        default="onnx",
        validation_alias="MODEL_BACKEND",
    )
    log_level: str = Field(default="INFO", validation_alias="LOG_LEVEL")


@lru_cache
def get_settings() -> Settings:
    """Retorna a instância única (em cache) de :class:`Settings`."""
    return Settings()


# --- Dados -------------------------------------------------------------------------------------
KAGGLE_DATASET = "raddar/chest-xrays-indiana-university"
"""Identificador do dataset de laudos da Indiana University no Kaggle."""

RAW_FILENAME = "indiana_reports.csv"
"""Arquivo de laudos dentro do dataset (o download chega como ``.csv.zip``)."""

COL_UID = "uid"
COL_FINDINGS = "findings"
COL_IMPRESSION = "impression"
COL_MESH = "MeSH"
COL_TEXT = "text"
COL_LABEL = "label"
COL_GROUP = "group"
DATASET_COLUMNS = (COL_UID, COL_TEXT, COL_LABEL, COL_GROUP)
"""Colunas do dataset processado. Só ``text`` é usada como feature."""

SPLIT_COLUMNS = ("uid", "split", "wave")
SPLIT_TRAIN = "train"
SPLIT_HOLDOUT = "holdout"
DATASET_FILENAME = "dataset.parquet"
SPLITS_FILENAME = "splits.parquet"
WAVES_FILENAME = "waves.json"

# --- Rotulagem ---------------------------------------------------------------------------------
MESH_ITEM_SEPARATOR = ";"
MESH_PART_SEPARATOR = "/"
MESH_NORMAL_TERM = "normal"
URGENT_TERMS = frozenset(
    {
        "Pleural Effusion",
        "Airspace Disease",
        "Pulmonary Edema",
        "Pulmonary Congestion",
        "Pneumonia",
        "Consolidation",
        "Pneumothorax",
        "Infiltrate",
        "Mass",
        "Heart Failure",
        "Fractures, Bone",
    }
)
"""Termos MeSH de achado agudo. ``Foreign Bodies`` fica de fora (auditoria: sem achado agudo)."""

MILD_QUALIFIERS = frozenset({"borderline", "mild", "minimal", "small", "healed", "chronic", "old"})
"""Qualificadores que rebaixam um achado urgente para atenção (regra de gravidade)."""

DROP_TERMS = frozenset({"No Indexing", "Technical Quality of Image Unsatisfactory"})
"""Termos que não carregam rótulo clínico: laudos só com eles são descartados."""

ANONYMIZATION_PATTERN = r"\bX{2,}\b"
"""Tokens de anonimização do corpus (``XXXX``)."""

# --- Validação de dados ------------------------------------------------------------------------
MIN_ROWS = 2_000
URGENT_RATIO_RANGE = (0.05, 0.20)

# --- Split e ondas -----------------------------------------------------------------------------
HOLDOUT_FOLDS = 5
"""O holdout é 1 fold de ``StratifiedGroupKFold(5)``, ou seja, cerca de 20%."""

WAVE_FRACTIONS = (0.5, 0.75, 1.0)
"""Fração cumulativa do treino liberada em cada onda."""

# --- Modelagem ---------------------------------------------------------------------------------
CV_FOLDS = 5
F_BETA = 2.0
"""F2: o recall pesa 2x a precisão (critério clínico para a classe urgente)."""

THRESHOLD_GRID = tuple(round(0.05 * i, 2) for i in range(1, 20))
"""Limiares candidatos para P(urgente): 0,05 a 0,95."""

DEFAULT_URGENT_THRESHOLD = 0.5
TIE_TOLERANCE = 0.005
"""Diferença de F2 abaixo da qual dois candidatos são considerados empatados."""

SIMPLICITY_ORDER = ("logreg", "complement_nb", "linearsvc", "random_forest")
"""Desempate: do mais simples ao mais complexo."""

TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2
LOGREG_MAX_ITER = 2_000
RF_N_ESTIMATORS = 300
SVC_CALIBRATION_CV = 3

BOOTSTRAP_ITERATIONS = 1_000
CI_LEVEL = 0.95

NEGATION_WINDOW = 5
"""Janela (em tokens) antes de um termo em que uma negação o anula, no baseline de regras."""

# --- Registro de modelos -----------------------------------------------------------------------
MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"
JOBLIB_COMPRESS = 3
VERSION_HASH_CHARS = 8
