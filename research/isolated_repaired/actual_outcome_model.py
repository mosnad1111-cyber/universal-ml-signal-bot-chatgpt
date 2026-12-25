"""Runtime adapter for the real-trade outcome meta-model.

All model history comes from RESEARCH_DATABASE_URL through load_read_only().
No hypothetical labels are created and the source database is never written.
"""
import os
import time
from datetime import datetime, timezone

from .replay_walkforward import (
    MIN_CLASS,
    MIN_ROWS,
    SNAPSHOT_FEATURES,
    _dt,
    _eligible_for_new_lifecycle,
    fit,
    load_read_only,
)


class ActualOutcomeModel:
    def __init__(self, database_url=None, refresh_seconds=300):
        self.database_url = database_url or os.getenv(
            "RESEARCH_DATABASE_URL", ""
        ).strip()
        self.refresh_seconds = max(30, int(refresh_seconds))
        self.predictor = None
        self.last_refresh = 0.0
        self.training_rows = 0
        self.tp_rows = 0
        self.sl_rows = 0
        self.feature_count = 0
        self.last_error = None

    @property
    def ready(self):
        return self.predictor is not None

    def refresh(self, force=False, now=None):
        """Refresh from completed original trades in a read-only DB session."""
        current = now or datetime.now(timezone.utc)
        if not self.database_url:
            self.last_error = "RESEARCH_DATABASE_URL is not configured"
            return False
        if not force and time.monotonic() - self.last_refresh < self.refresh_seconds:
            return self.predictor is not None

        try:
            rows = load_read_only(self.database_url)
            matured = [
                dict(row) for row in rows
                if row.get("closed_at")
                and _dt(row["closed_at"]) < current
                and row.get("result") in ("TP", "SL")
                and row.get("features_json") is not None
                and _eligible_for_new_lifecycle(row)
            ]
            self.training_rows = len(matured)
            self.tp_rows = sum(
                row["result"] == "TP" for row in matured
            )
            self.sl_rows = self.training_rows - self.tp_rows
            if (
                self.training_rows < MIN_ROWS
                or min(self.tp_rows, self.sl_rows) < MIN_CLASS
            ):
                self.predictor = None
                self.feature_count = 0
                self.last_error = (
                    "insufficient matured actual trades: "
                    f"rows={self.training_rows}, TP={self.tp_rows}, "
                    f"SL={self.sl_rows}"
                )
                self.last_refresh = time.monotonic()
                return False

            self.predictor = fit(matured)
            self.feature_count = int(
                getattr(self.predictor, "feature_count", 0)
            )
            self.last_error = None
            self.last_refresh = time.monotonic()
            return True
        except Exception as exc:
            self.predictor = None
            self.feature_count = 0
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.last_refresh = time.monotonic()
            return False

    @staticmethod
    def _snapshot(row, direction, ai_prob, score, symbol=None, timeframe=None):
        """Keep runtime columns exactly aligned with the offline model schema."""
        features = {}
        for key in SNAPSHOT_FEATURES:
            value = row.get(key)
            try:
                if value is not None:
                    number = float(value)
                    if number == number and abs(number) != float("inf"):
                        features[key] = number
            except (TypeError, ValueError):
                continue
        return {
            "symbol": str(symbol or row.get("symbol") or ""),
            "timeframe": str(timeframe or row.get("timeframe") or ""),
            "direction": direction,
            "ai_prob": float(ai_prob),
            "score": float(score),
            "features_json": features,
        }

    def predict(
        self, row, direction, ai_prob, score, symbol=None, timeframe=None
    ):
        """Predict the next setup; original AI probability/score are inputs."""
        if not self.refresh():
            return None
        try:
            snapshot = self._snapshot(
                row,
                direction,
                ai_prob,
                score,
                symbol=symbol,
                timeframe=timeframe,
            )
            return float(self.predictor(snapshot))
        except Exception as exc:
            self.last_error = (
                f"prediction {type(exc).__name__}: {exc}"
            )
            return None
