"""Configuration, default watchlist, risk settings, and trusted source rules."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from signal_desk.models import AssetSpec, PortfolioConfig, RunMode, WatchlistConfig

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

    @classmethod
    def from_env(cls, env_file: Optional[Path] = None) -> DeskSettings:
        """Construct DeskSettings from process environment (and optional .env file)."""
        load_dotenv(dotenv_path=env_file, override=False)
        raw_mode = (os.getenv("SIGNAL_DESK_MODE") or RunMode.FIXTURE.value).strip().lower()
        mode = RunMode(raw_mode)

        timeout_raw = os.getenv("SIGNAL_DESK_HTTP_TIMEOUT_S")
        http_timeout_s = float(timeout_raw) if timeout_raw else 15.0

        return cls(
            mode=mode,
            llm_provider=(os.getenv("SIGNAL_DESK_LLM_PROVIDER") or "openai").strip(),
            llm_model=(os.getenv("SIGNAL_DESK_LLM_MODEL") or "gpt-4o-mini").strip(),
            openai_api_key=os.getenv("OPENAI_API_KEY") or None,
            openai_base_url=os.getenv("OPENAI_BASE_URL") or None,
            gemini_api_key=os.getenv("GEMINI_API_KEY") or None,
            data_dir=Path(os.getenv("SIGNAL_DESK_DATA_DIR") or "data"),
            fixture_dir=Path(os.getenv("SIGNAL_DESK_FIXTURE_DIR") or "data/fixtures"),
            cache_dir=Path(os.getenv("SIGNAL_DESK_CACHE_DIR") or "data/cache"),
            runs_dir=Path(os.getenv("SIGNAL_DESK_RUNS_DIR") or "data/runs"),
            http_timeout_s=http_timeout_s,
            user_agent=(
                os.getenv("SIGNAL_DESK_USER_AGENT")
                or "PromptWaves-SignalDesk/0.1 (research-educational)"
            ),
        )


@lru_cache(maxsize=1)
def get_settings() -> DeskSettings:
    """Return cached runtime settings."""
    return DeskSettings.from_env()
