"""Configuration, default watchlist, risk settings, and trusted source rules."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Optional, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from signal_desk.models import AssetSpec, PortfolioConfig, RunMode, WatchlistConfig

_T = TypeVar("_T", bound=BaseModel)

BENCHMARK_SYMBOL = "^NSEI"

DEFAULT_EQUITIES: tuple[AssetSpec, ...] = (
    AssetSpec(
        symbol="TCS",
        name="Tata Consultancy Services Limited",
        sector="IT Services",
        exchange="NSE",
        market_ticker="TCS.NS",
        isin="INE467B01029",
        is_benchmark=False,
    ),
    AssetSpec(
        symbol="INFY",
        name="Infosys Limited",
        sector="IT Services",
        exchange="NSE",
        market_ticker="INFY.NS",
        isin="INE009A01021",
        is_benchmark=False,
    ),
    AssetSpec(
        symbol="HDFCBANK",
        name="HDFC Bank Limited",
        sector="Financial Services",
        exchange="NSE",
        market_ticker="HDFCBANK.NS",
        isin="INE040A01034",
        is_benchmark=False,
    ),
)

DEFAULT_BENCHMARK = AssetSpec(
    symbol=BENCHMARK_SYMBOL,
    name="NIFTY 50",
    sector="Benchmark",
    exchange="NSE",
    market_ticker=BENCHMARK_SYMBOL,
    is_benchmark=True,
)

DEFAULT_WATCHLIST = WatchlistConfig(
    equities=list(DEFAULT_EQUITIES),
    benchmark=DEFAULT_BENCHMARK,
)

DEFAULT_PORTFOLIO_CONFIG = PortfolioConfig(
    starting_cash=1_000_000.0,
    max_position_weight=0.25,
    max_sector_weight=0.40,
    drawdown_trigger=0.10,
    drawdown_cash_floor=0.50,
    currency="INR",
)

# Official / primary Indian market and macro domains for trust-gating
TRUSTED_PRIMARY_DOMAINS: tuple[str, ...] = (
    "rbi.org.in",
    "nseindia.com",
    "nseindia.in",
    "nsearchives.nseindia.com",
    "nsearchives.nseindia.in",
    "bseindia.com",
    "sebi.gov.in",
    "data.sec.gov",
    "sec.gov",
    "tcs.com",
    "infosys.com",
    "hdfcbank.com",
)

DEFAULT_MACRO_DOMAINS: tuple[str, ...] = ("rbi.org.in",)

DEFAULT_LIVE_RBI_URLS: tuple[str, ...] = (
    "https://www.rbi.org.in/scripts/bs_pressreleasedisplay.aspx?prid=64116",
)

DEFAULT_SECTOR_MACRO_TILTS: dict[str, float] = {
    "Financial Services": -0.045,
    "Banking": -0.045,
    "BFSI": -0.045,
}


def _load_json_or_path(raw_value: Optional[str], model_cls: type[_T], project_root: Path) -> Optional[_T]:
    if not raw_value or not raw_value.strip():
        return None
    cleaned = raw_value.strip()
    if cleaned.startswith("{"):
        return model_cls.model_validate_json(cleaned)
    candidate = Path(cleaned)
    if not candidate.is_absolute():
        candidate = project_root / candidate
    if not candidate.exists():
        raise FileNotFoundError(f"Config JSON file not found for {model_cls.__name__}: {candidate}")
    return model_cls.model_validate_json(candidate.read_text(encoding="utf-8"))


def _parse_str_tuple(raw_value: Optional[str], default: tuple[str, ...]) -> tuple[str, ...]:
    if not raw_value or not raw_value.strip():
        return default
    cleaned = raw_value.strip()
    if cleaned.startswith("["):
        items = json.loads(cleaned)
        return tuple(str(item).strip() for item in items if str(item).strip())
    return tuple(part.strip() for part in cleaned.split(",") if part.strip())


def _parse_sector_tilts(raw_value: Optional[str]) -> dict[str, float]:
    if not raw_value or not raw_value.strip():
        return dict(DEFAULT_SECTOR_MACRO_TILTS)
    parsed = json.loads(raw_value.strip())
    if not isinstance(parsed, dict):
        raise ValueError("SIGNAL_DESK_SECTOR_MACRO_TILTS_JSON must be a JSON object")
    return {str(k): float(v) for k, v in parsed.items()}


class DeskSettings(BaseModel):
    """Runtime settings loaded from environment variables with offline-safe defaults."""

    model_config = ConfigDict(extra="ignore")

    mode: RunMode = RunMode.FIXTURE
    llm_provider: str = "openai"
    llm_model: str = "gpt-4o-mini"
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None
    gemini_api_key: Optional[str] = None

    project_root: Path = Field(default_factory=lambda: Path(__file__).resolve().parents[2])
    data_dir: Path = Field(default=Path("data"))
    fixture_dir: Path = Field(default=Path("data/fixtures"))
    cache_dir: Path = Field(default=Path("data/cache"))
    runs_dir: Path = Field(default=Path("data/runs"))

    http_timeout_s: float = Field(default=15.0, gt=0.0)
    user_agent: str = "PromptWaves-SignalDesk/0.1 (research-educational)"

    watchlist: WatchlistConfig = Field(default_factory=lambda: DEFAULT_WATCHLIST)
    portfolio: PortfolioConfig = Field(default_factory=lambda: DEFAULT_PORTFOLIO_CONFIG)
    horizon_sessions: int = Field(default=20, ge=1)
    method_version: str = "v1.0"

    trusted_primary_domains: tuple[str, ...] = TRUSTED_PRIMARY_DOMAINS
    macro_domains: tuple[str, ...] = DEFAULT_MACRO_DOMAINS
    live_rbi_urls: tuple[str, ...] = DEFAULT_LIVE_RBI_URLS
    sector_macro_tilts: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_SECTOR_MACRO_TILTS))
    default_macro_tilt: float = -0.02

    stale_after_hours: float = Field(default=72.0, gt=0.0)
    delayed_after_minutes: float = Field(default=20.0, gt=0.0)
    min_eval_sample_size: int = Field(default=3, ge=1)
    min_train_obs: int = Field(default=40, ge=1)
    max_shock_input_chars: int = Field(default=4000, ge=100)
    max_shocks_per_session: int = Field(default=25, ge=1)
    llm_max_calls: int = Field(default=12, ge=1)
    llm_max_input_chars: int = Field(default=12_000, ge=500)

    def resolve_path(self, path: Path) -> Path:
        """Resolve a relative data path against project_root."""
        return path if path.is_absolute() else (self.project_root / path)

    @property
    def has_llm_credentials(self) -> bool:
        """Return True when an API key for the configured LLM provider is available."""
        provider = self.llm_provider.lower()
        if provider == "gemini":
            return bool(self.gemini_api_key)
        return bool(self.openai_api_key)

    def macro_tilt_for_sector(self, sector: str) -> float:
        """Return configured macro-tightening tilt for a sector, falling back to default."""
        if sector in self.sector_macro_tilts:
            return float(self.sector_macro_tilts[sector])
        lowered = sector.strip().lower()
        for key, val in self.sector_macro_tilts.items():
            if key.strip().lower() == lowered:
                return float(val)
        return float(self.default_macro_tilt)

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> DeskSettings:
        """Construct DeskSettings from process environment (and optional .env file)."""
        load_dotenv(dotenv_path=env_file, override=False)
        project_root = Path(__file__).resolve().parents[2]
        raw_mode = (os.getenv("SIGNAL_DESK_MODE") or RunMode.FIXTURE.value).strip().lower()
        mode = RunMode(raw_mode)

        timeout_raw = os.getenv("SIGNAL_DESK_HTTP_TIMEOUT_S")
        http_timeout_s = float(timeout_raw) if timeout_raw else 15.0

        watchlist = _load_json_or_path(
            os.getenv("SIGNAL_DESK_WATCHLIST_JSON"), WatchlistConfig, project_root
        ) or DEFAULT_WATCHLIST
        portfolio = _load_json_or_path(
            os.getenv("SIGNAL_DESK_PORTFOLIO_JSON"), PortfolioConfig, project_root
        ) or DEFAULT_PORTFOLIO_CONFIG

        horizon_raw = os.getenv("SIGNAL_DESK_HORIZON_SESSIONS")
        stale_raw = os.getenv("SIGNAL_DESK_STALE_AFTER_HOURS")
        delayed_raw = os.getenv("SIGNAL_DESK_DELAYED_AFTER_MINUTES")
        min_eval_raw = os.getenv("SIGNAL_DESK_MIN_EVAL_SAMPLE_SIZE")
        min_train_raw = os.getenv("SIGNAL_DESK_MIN_TRAIN_OBS")
        max_chars_raw = os.getenv("SIGNAL_DESK_MAX_SHOCK_INPUT_CHARS")
        max_shocks_raw = os.getenv("SIGNAL_DESK_MAX_SHOCKS_PER_SESSION")
        llm_calls_raw = os.getenv("SIGNAL_DESK_LLM_MAX_CALLS")
        llm_chars_raw = os.getenv("SIGNAL_DESK_LLM_MAX_INPUT_CHARS")

        return cls(
            mode=mode,
            llm_provider=(os.getenv("SIGNAL_DESK_LLM_PROVIDER") or "openai").strip(),
            llm_model=(os.getenv("SIGNAL_DESK_LLM_MODEL") or "gpt-4o-mini").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            project_root=project_root,
            data_dir=Path(os.getenv("SIGNAL_DESK_DATA_DIR") or "data"),
            fixture_dir=Path(os.getenv("SIGNAL_DESK_FIXTURE_DIR") or "data/fixtures"),
            cache_dir=Path(os.getenv("SIGNAL_DESK_CACHE_DIR") or "data/cache"),
            runs_dir=Path(os.getenv("SIGNAL_DESK_RUNS_DIR") or "data/runs"),
            http_timeout_s=http_timeout_s,
            user_agent=(
                os.getenv("SIGNAL_DESK_USER_AGENT")
                or "PromptWaves-SignalDesk/0.1 (research-educational)"
            ),
            watchlist=watchlist,
            portfolio=portfolio,
            horizon_sessions=int(horizon_raw) if horizon_raw else 20,
            method_version=(os.getenv("SIGNAL_DESK_METHOD_VERSION") or "v1.0").strip(),
            trusted_primary_domains=_parse_str_tuple(
                os.getenv("SIGNAL_DESK_TRUSTED_DOMAINS"), TRUSTED_PRIMARY_DOMAINS
            ),
            macro_domains=_parse_str_tuple(
                os.getenv("SIGNAL_DESK_MACRO_DOMAINS"), DEFAULT_MACRO_DOMAINS
            ),
            live_rbi_urls=_parse_str_tuple(
                os.getenv("SIGNAL_DESK_LIVE_RBI_URLS"), DEFAULT_LIVE_RBI_URLS
            ),
            sector_macro_tilts=_parse_sector_tilts(os.getenv("SIGNAL_DESK_SECTOR_MACRO_TILTS_JSON")),
            stale_after_hours=float(stale_raw) if stale_raw else 72.0,
            delayed_after_minutes=float(delayed_raw) if delayed_raw else 20.0,
            min_eval_sample_size=int(min_eval_raw) if min_eval_raw else 3,
            min_train_obs=int(min_train_raw) if min_train_raw else 40,
            max_shock_input_chars=int(max_chars_raw) if max_chars_raw else 4000,
            max_shocks_per_session=int(max_shocks_raw) if max_shocks_raw else 25,
            llm_max_calls=int(llm_calls_raw) if llm_calls_raw else 12,
            llm_max_input_chars=int(llm_chars_raw) if llm_chars_raw else 12_000,
        )


@lru_cache(maxsize=1)
def get_settings() -> DeskSettings:
    """Return cached runtime settings."""
    return DeskSettings.from_env()
