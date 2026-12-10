"""Snapshot cache persisting verified market snapshots with strict RunMode separation."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from pydantic import Field

from signal_desk.adapters.prices import PriceSnapshot, apply_freshness_status
from signal_desk.config import DeskSettings, get_settings
from signal_desk.models import DeskModel, EvidenceRecord, FactItem, FreshnessStatus, RunMode

_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class SnapshotModeMismatchError(ValueError):
    """Raised when attempting to load or mix a snapshot across incompatible RunModes."""


class CachedSnapshot(DeskModel):
    """Serialized point-in-time market context cached under a specific RunMode."""

    snapshot_id: str = Field(min_length=1)
    mode: RunMode
    saved_at: datetime
    prices: dict[str, PriceSnapshot] = Field(default_factory=dict)
    evidences: list[EvidenceRecord] = Field(default_factory=list)
    facts: list[FactItem] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


def _validate_snapshot_id(snapshot_id: str) -> str:
    cleaned = snapshot_id.strip()
    if not cleaned or not _SAFE_ID_RE.match(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid snapshot_id for cache path: {snapshot_id!r}")
    return cleaned


class SnapshotCache:
    """Disk-backed snapshot store segregating LIVE, REPLAY, and FIXTURE snapshots."""

    def __init__(
        self,
        cache_dir: Optional[Path] = None,
        *,
        settings: Optional[DeskSettings] = None,
    ) -> None:
        cfg = settings or get_settings()
        base = cache_dir if cache_dir is not None else cfg.cache_dir
        self.base_dir = cfg.resolve_path(base)

    def _mode_dir(self, mode: RunMode) -> Path:
        return self.base_dir / mode.value

    def _snapshot_path(self, snapshot_id: str, mode: RunMode) -> Path:
        safe_id = _validate_snapshot_id(snapshot_id)
        return self._mode_dir(mode) / f"{safe_id}.json"

    def save_snapshot(
        self,
        *,
        snapshot_id: str,
        mode: RunMode,
        prices: dict[str, PriceSnapshot],
        evidences: list[EvidenceRecord],
        facts: list[FactItem],
        warnings: Optional[list[str]] = None,
        saved_at: Optional[datetime] = None,
    ) -> Path:
        """Persist a verified snapshot JSON under its RunMode directory with UTC timestamp."""
        ts = saved_at or datetime.now(timezone.utc)
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        else:
            ts = ts.astimezone(timezone.utc)

        payload = CachedSnapshot(
            snapshot_id=_validate_snapshot_id(snapshot_id),
            mode=mode,
            saved_at=ts,
            prices=prices,
            evidences=evidences,
            facts=facts,
            warnings=list(warnings or []),
        )
        target = self._snapshot_path(snapshot_id, mode)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(payload.model_dump_json(indent=2) + "\n", encoding="utf-8")
        return target

    def load_snapshot(
        self,
        snapshot_id: str,
        mode: RunMode,
        *,
        now: Optional[datetime] = None,
        stale_after_hours: float = 72.0,
    ) -> CachedSnapshot:
        """Load a cached snapshot strictly for the requested RunMode and flag stale data."""
        target = self._snapshot_path(snapshot_id, mode)
        if not target.exists():
            for other_mode in RunMode:
                if other_mode == mode:
                    continue
                other_path = self._snapshot_path(snapshot_id, other_mode)
                if other_path.exists():
                    raise SnapshotModeMismatchError(
                        f"Snapshot {snapshot_id!r} belongs to mode={other_mode.value}, "
                        f"cannot load under mode={mode.value}."
                    )
            raise FileNotFoundError(
                f"Cached snapshot {snapshot_id!r} not found for mode={mode.value} at {target}"
            )

        raw = json.loads(target.read_text(encoding="utf-8"))
        cached = CachedSnapshot.model_validate(raw)
        if cached.mode != mode:
            raise SnapshotModeMismatchError(
                f"Cached snapshot mode={cached.mode.value} does not match requested mode={mode.value}."
            )

        ref_now = now or datetime.now(timezone.utc)
        if ref_now.tzinfo is None:
            ref_now = ref_now.replace(tzinfo=timezone.utc)
        else:
            ref_now = ref_now.astimezone(timezone.utc)

        updated_warnings = list(cached.warnings)
        cache_age_hours = max(0.0, (ref_now - cached.saved_at.astimezone(timezone.utc)).total_seconds() / 3600.0)
        if cache_age_hours > stale_after_hours:
            updated_warnings.append(
                f"Cached snapshot {cached.snapshot_id} is stale ({cache_age_hours:.1f}h old)."
            )

        updated_prices: dict[str, PriceSnapshot] = {}
        for symbol, snap in cached.prices.items():
            refreshed = apply_freshness_status(
                snap,
                now=ref_now,
                stale_after_hours=stale_after_hours,
            )
            if refreshed.freshness_status == FreshnessStatus.STALE:
                updated_warnings.append(
                    f"Price snapshot for {symbol} is STALE ({refreshed.delay_note})"
                )
            updated_prices[symbol] = refreshed

        return cached.model_copy(
            update={
                "prices": updated_prices,
                "warnings": list(dict.fromkeys(updated_warnings)),
            }
        )

    def list_snapshots(self, mode: Optional[RunMode] = None) -> list[str]:
        """List cached snapshot IDs for a given RunMode or across all modes."""
        modes = [mode] if mode is not None else list(RunMode)
        ids: list[str] = []
        for m in modes:
            mdir = self._mode_dir(m)
            if not mdir.exists():
                continue
            for path in sorted(mdir.glob("*.json")):
                ids.append(path.stem)
        return ids

    def latest_snapshot(
        self,
        mode: RunMode,
        *,
        now: Optional[datetime] = None,
        stale_after_hours: float = 72.0,
    ) -> Optional[CachedSnapshot]:
        """Return the most recently saved snapshot for the given RunMode, if any."""
        mdir = self._mode_dir(mode)
        if not mdir.exists():
            return None
        files = sorted(mdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
        if not files:
            return None
        return self.load_snapshot(
            files[0].stem,
            mode,
            now=now,
            stale_after_hours=stale_after_hours,
        )
