from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv as _dotenv_load
except ImportError:  # pragma: no cover - fallback for pre-install environments
    def _dotenv_load(dotenv_path: Optional[Path] = None) -> bool:
        return False


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = BASE_DIR / "output"
DEFAULT_STANDARDIZED_TITLES_PATHS = (
    BASE_DIR / "standardized_job_titles.csv",
    BASE_DIR / "1.standardized_job_titles.csv",
)
DEFAULT_JOB_CATEGORIES_PATHS = (
    BASE_DIR / "job_categories.csv",
    BASE_DIR / "2.job_categories.csv",
)


class ConfigError(RuntimeError):
    pass


def _get_env(name: str, default: Optional[str] = None) -> Optional[str]:
    value = os.getenv(name, default)
    if value is None:
        return None
    value = value.strip()
    return value or default


def _require_env(name: str) -> str:
    value = _get_env(name)
    if not value:
        env_file = BASE_DIR / ".env"
        raise ConfigError(
            f"Missing required environment variable: {name}. "
            f"Set it in your environment or create {env_file} "
            f"(copy from {BASE_DIR / '.env.example'} and fill in DB_* and ANTHROPIC_API_KEY)."
        )
    return value


def _coerce_int(name: str, default: int) -> int:
    raw = _get_env(name)
    if raw is None:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"Environment variable {name} must be an integer.") from exc


def _coerce_bool(name: str, default: bool = False) -> bool:
    raw = _get_env(name)
    if raw is None:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _resolve_existing_path(explicit: Optional[str], fallbacks: tuple[Path, ...], label: str) -> Path:
    if explicit:
        candidate = Path(explicit).expanduser()
        if candidate.exists():
            return candidate
        raise ConfigError(f"{label} does not exist: {candidate}")

    for fallback in fallbacks:
        if fallback.exists():
            return fallback

    tried = ", ".join(str(path) for path in fallbacks)
    raise ConfigError(f"Unable to locate {label}. Checked: {tried}")


@dataclass(frozen=True)
class DatabaseConfig:
    host: str
    port: int
    database: str
    user: str
    password: str
    source_table: Optional[str]
    id_column: str
    work_experience_column: str
    education_column: str
    it_skills_column: str
    industry_column: Optional[str]
    connect_timeout_seconds: int = 10
    read_timeout_seconds: int = 30
    write_timeout_seconds: int = 30


@dataclass(frozen=True)
class AnthropicConfig:
    api_key: str
    model: str
    max_output_tokens: int
    temperature: float
    max_retries: int
    input_tokens_per_minute: int


@dataclass(frozen=True)
class RuntimeConfig:
    standardized_titles_csv: Path
    job_categories_csv: Path
    output_dir: Path
    default_fetch_limit: int
    default_profile_batch_size: int
    default_claude_profile_batch_size: int
    max_positions_per_profile: int
    log_level: str
    include_undated_positions: bool


@dataclass(frozen=True)
class AppConfig:
    database: DatabaseConfig
    anthropic: AnthropicConfig
    runtime: RuntimeConfig

    def ensure_output_dir(self) -> Path:
        self.runtime.output_dir.mkdir(parents=True, exist_ok=True)
        return self.runtime.output_dir


def load_config(*, require_database: bool = True) -> AppConfig:
    # Project .env first, then cwd (so running from repo root always picks up F:\test\.env).
    _dotenv_load(BASE_DIR / ".env")
    _dotenv_load()

    if require_database:
        database = DatabaseConfig(
            host=_require_env("DB_HOST"),
            port=_coerce_int("DB_PORT", 3306),
            database=_require_env("DB_NAME"),
            user=_require_env("DB_USER"),
            password=_require_env("DB_PASS"),
            source_table=_get_env("SOURCE_TABLE"),
            id_column=_get_env("SOURCE_ID_COLUMN", "profile_id") or "profile_id",
            work_experience_column=_get_env("SOURCE_WORK_EXPERIENCE_COLUMN", "work_experience") or "work_experience",
            education_column=_get_env("SOURCE_EDUCATION_COLUMN", "education") or "education",
            it_skills_column=_get_env("SOURCE_IT_SKILLS_COLUMN", "it_skills") or "it_skills",
            industry_column=_get_env("SOURCE_INDUSTRY_COLUMN", "industry"),
            connect_timeout_seconds=_coerce_int("DB_CONNECT_TIMEOUT_SECONDS", 10),
            read_timeout_seconds=_coerce_int("DB_READ_TIMEOUT_SECONDS", 30),
            write_timeout_seconds=_coerce_int("DB_WRITE_TIMEOUT_SECONDS", 30),
        )
    else:
        database = DatabaseConfig(
            host=_get_env("DB_HOST") or "127.0.0.1",
            port=_coerce_int("DB_PORT", 3306),
            database=_get_env("DB_NAME") or "offline",
            user=_get_env("DB_USER") or "offline",
            password=_get_env("DB_PASS") or "offline",
            source_table=_get_env("SOURCE_TABLE"),
            id_column=_get_env("SOURCE_ID_COLUMN", "profile_id") or "profile_id",
            work_experience_column=_get_env("SOURCE_WORK_EXPERIENCE_COLUMN", "work_experience") or "work_experience",
            education_column=_get_env("SOURCE_EDUCATION_COLUMN", "education") or "education",
            it_skills_column=_get_env("SOURCE_IT_SKILLS_COLUMN", "it_skills") or "it_skills",
            industry_column=_get_env("SOURCE_INDUSTRY_COLUMN", "industry"),
            connect_timeout_seconds=_coerce_int("DB_CONNECT_TIMEOUT_SECONDS", 10),
            read_timeout_seconds=_coerce_int("DB_READ_TIMEOUT_SECONDS", 30),
            write_timeout_seconds=_coerce_int("DB_WRITE_TIMEOUT_SECONDS", 30),
        )

    anthropic = AnthropicConfig(
        api_key=_require_env("ANTHROPIC_API_KEY"),
        model=_get_env("ANTHROPIC_MODEL", "claude-3-7-sonnet-latest") or "claude-3-7-sonnet-latest",
        max_output_tokens=_coerce_int("ANTHROPIC_MAX_OUTPUT_TOKENS", 8192),
        temperature=float(_get_env("ANTHROPIC_TEMPERATURE", "0") or "0"),
        max_retries=_coerce_int("ANTHROPIC_MAX_RETRIES", 2),
        input_tokens_per_minute=_coerce_int("ANTHROPIC_INPUT_TOKENS_PER_MINUTE", 30000),
    )

    runtime = RuntimeConfig(
        standardized_titles_csv=_resolve_existing_path(
            _get_env("STANDARDIZED_TITLES_CSV"),
            DEFAULT_STANDARDIZED_TITLES_PATHS,
            "standardized titles CSV",
        ),
        job_categories_csv=_resolve_existing_path(
            _get_env("JOB_CATEGORIES_CSV"),
            DEFAULT_JOB_CATEGORIES_PATHS,
            "job categories CSV",
        ),
        output_dir=Path(_get_env("OUTPUT_DIR", str(DEFAULT_OUTPUT_DIR)) or DEFAULT_OUTPUT_DIR),
        default_fetch_limit=_coerce_int("DEFAULT_FETCH_LIMIT", 50),
        default_profile_batch_size=_coerce_int("DEFAULT_PROFILE_BATCH_SIZE", 25),
        default_claude_profile_batch_size=_coerce_int("DEFAULT_CLAUDE_PROFILE_BATCH_SIZE", 10),
        max_positions_per_profile=_coerce_int("MAX_POSITIONS_PER_PROFILE", 25),
        log_level=_get_env("LOG_LEVEL", "INFO") or "INFO",
        include_undated_positions=_coerce_bool("INCLUDE_UNDATED_POSITIONS", False),
    )

    return AppConfig(database=database, anthropic=anthropic, runtime=runtime)
