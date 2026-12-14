"""Configuração central do projeto: constantes, caminhos e variáveis de ambiente."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_SEED = 42
"""Semente global de reprodutibilidade."""

ModelBackend = Literal["sklearn", "onnx"]
"""Backends de inferência suportados."""

MAX_TEXT_CHARS = 20_000
"""Tamanho máximo (caracteres) de um laudo na API; ``Settings.max_text_chars`` só reduz."""
MAX_BATCH = 64
"""Máximo de laudos por requisição em lote; ``Settings.max_batch`` só reduz."""
DEFAULT_API_WARMUP_REQUESTS = 20
DEFAULT_API_URL = "http://api:8000"
"""URL da API vista de dentro da rede do compose (usada pela DAG para pedir o reload)."""
"""Chamadas de aquecimento do modelo na subida da API."""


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
    admin_token: SecretStr | None = Field(default=None, validation_alias="ADMIN_TOKEN")
    api_url: str = DEFAULT_API_URL
    api_warmup_requests: int = Field(default=DEFAULT_API_WARMUP_REQUESTS, ge=0)
    max_text_chars: int = Field(default=MAX_TEXT_CHARS, ge=1, le=MAX_TEXT_CHARS)
    max_batch: int = Field(default=MAX_BATCH, ge=1, le=MAX_BATCH)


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

# --- Inferência e API --------------------------------------------------------------------------
ONNX_FILENAME = "model.onnx"
"""Artefato ONNX do campeão (gerado na Etapa 4)."""

API_TITLE = "Triagem de laudos de raio-X de tórax"
API_PREFIX_ADMIN = "/admin"
ADMIN_TOKEN_HEADER = "X-Admin-Token"
REQUEST_ID_HEADER = "X-Request-ID"
REQUEST_ID_MAX_CHARS = 64
"""Tamanho máximo aceito para um ``X-Request-ID`` vindo do cliente."""

WARMUP_TEXTS = (
    "the heart is normal in size. the lungs are clear. no pleural effusion or pneumothorax.",
    "small calcified granuloma in the right upper lobe. mild degenerative changes of the spine.",
    "large right pneumothorax with pleural effusion and basilar consolidation, likely pneumonia.",
    "cardiomegaly with pulmonary vascular congestion and bibasilar airspace disease.",
)
"""Textos sintéticos fixos do warm-up (escritos para o projeto; não vêm do dataset)."""

# --- Benchmark de latência ---------------------------------------------------------------------
BENCH_WARMUP = 200
BENCH_MEASURED = 2_000
BENCH_BATCH_SIZES = (1, 8, 32)
BENCH_HTTP_TIMEOUT_S = 30.0
BENCH_REPORTS_SUBDIR = "latency"
LATENCY_SLO_P95_MS = 50.0
"""Meta de serviço: p95 por laudo via HTTP (lote 1) abaixo deste valor, em ms."""

# --- Orquestração (passos do pipeline, quality gate e DAG) -------------------------------------
MAX_WAVE = len(WAVE_FRACTIONS)
"""Última onda de treino disponível."""

LABEL_NOISE_MAX = 0.5
"""Fração máxima de rótulos embaralhados (só para demonstrar que o gate recusa um modelo pior)."""

DATASET_META_FILENAME = "dataset_meta.json"
"""Metadados do dataset processado (hash dos dados brutos, regra de gravidade, contagens)."""

GATE_FILENAME = "gate.json"
GATE_REPORT_SUBDIR = "gate"
TRAINING_REPORT_SUBDIR = "training"
TRAINING_LATEST_REPORT = "latest.md"

ONNX_PARITY_PENDING_REASON = "paridade ONNX: entra na Etapa 4"
"""Motivo registrado enquanto a checagem de paridade ONNX não existe (hoje sempre aprovada)."""

RELOAD_PATH = "/admin/reload"
RELOAD_TIMEOUT_S = 30.0
RELOAD_RETRIES = 3
RELOAD_BACKOFF_S = 5.0

# --- Métricas Prometheus -----------------------------------------------------------------------
METRICS_PATH = "/metrics"
METRIC_UNMATCHED_ROUTE = "unmatched"
"""Valor do rótulo ``route`` quando nenhuma rota casou (limita a cardinalidade)."""
METRIC_OTHER_METHOD = "OTHER"
"""Valor do rótulo ``method`` para métodos HTTP fora da lista padrão (limita a cardinalidade)."""
LATENCY_BUCKETS_S = (
    0.0005,
    0.001,
    0.0025,
    0.005,
    0.0075,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1,
    2.5,
)
"""Buckets de latência (s) com resolução de ms; o SLO de 50 ms é um dos limites."""
CONFIDENCE_BUCKETS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
TEXT_LENGTH_BUCKETS = (100, 250, 500, 1000, 2000, 5000, 20000)

# --- Gerador de carga --------------------------------------------------------------------------
LOAD_DEFAULT_RPS = 20.0
LOAD_DEFAULT_DURATION_S = 60.0
LOAD_DEFAULT_BATCH_FRACTION = 0.1
LOAD_DEFAULT_INVALID_FRACTION = 0.02
LOAD_DEFAULT_CONCURRENCY = 4
LOAD_BATCH_RANGE = (2, 16)
"""Tamanho mínimo e máximo dos lotes gerados pelo gerador de carga."""
