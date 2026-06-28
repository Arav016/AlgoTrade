from __future__ import annotations

import math
from collections.abc import Mapping
from datetime import date
from typing import Literal

import pandas as pd

from agent_schema import MacroRegime
from data.fred_fetcher import macro_series_to_frame


REQUIRED_MACRO_SERIES = (
    "FEDFUNDS",
    "CPIAUCSL",
    "UNRATE",
    "T10Y2Y",
    "VIXCLS",
    "GDPC1",
)
ANALYST_BUY_THRESHOLDS = {
    "RISK_ON": 0.60,
    "UNCERTAIN": 0.70,
    "RISK_OFF": 0.80,
}
SERIES_STALENESS_DAYS = {
    "FEDFUNDS": 45,
    "CPIAUCSL": 45,
    "UNRATE": 45,
    "T10Y2Y": 7,
    "VIXCLS": 7,
    "GDPC1": 125,
}
UNCERTAIN_CONFIDENCE = 0.30


class MacroWatcherError(ValueError):
    """Raised when macro inputs cannot support an auditable classification."""


class MacroWatcherAgent:
    """Weekly deterministic macro regime classifier."""

    def __init__(
        self,
        evaluation_weekday: int = 0,
        series_by_id: Mapping[str, pd.Series] | None = None,
        macro_data: pd.DataFrame | None = None,
    ) -> None:
        if evaluation_weekday not in range(7):
            raise ValueError("evaluation_weekday must be between 0 and 6.")
        self.evaluation_weekday = evaluation_weekday
        self._weekly_cache: dict[date, MacroRegime] = {}
        self._series_by_id = dict(series_by_id) if series_by_id is not None else None
        self._macro_data = macro_data.copy() if macro_data is not None else None

    def should_run(self, as_of_date: str | date | pd.Timestamp) -> bool:
        """Return whether the scheduled weekly result has not been computed."""
        return self._cached_result(as_of_date) is None

    def evaluate(
        self,
        macro_data: pd.DataFrame,
        as_of_date: str | date | pd.Timestamp | None = None,
    ) -> MacroRegime:
        """Classify the latest scheduled week using point-in-time macro data."""
        if as_of_date is not None:
            cached = self._cached_result(as_of_date)
            if cached is not None:
                return cached

        try:
            frame = _prepare_macro_frame(macro_data)
            requested = (
                _normalize_date(as_of_date)
                if as_of_date is not None
                else pd.Timestamp(frame.index.max()).normalize()
            )
            scheduled = _scheduled_date(requested, self.evaluation_weekday)
            cache_key = scheduled.date()

            available = frame.loc[frame.index <= scheduled]
            if available.empty:
                raise MacroWatcherError(
                    f"No macro observations are available by {scheduled.date()}."
                )

            stale_signals = _stale_macro_signals(frame, scheduled)
            if stale_signals:
                result = _uncertain_regime(
                    scheduled,
                    "Macro data is stale: " + "; ".join(stale_signals),
                    warning_signals=stale_signals,
                )
                self._weekly_cache[cache_key] = result
                return result

            observation_date = pd.Timestamp(available.index[-1]).normalize()
            metrics = _derive_metrics(available, observation_date)
            warning_signals, supportive_signals = _assess_signals(metrics)
            regime = _classify_regime(
                len(warning_signals),
                len(supportive_signals),
            )
            cycle_stage = _classify_cycle_stage(metrics)
            fed_stance = _classify_fed_stance(metrics)
            sectors_to_favor, sectors_to_avoid = _recommend_sectors(
                cycle_stage,
                fed_stance,
                regime,
            )

            result = MacroRegime(
                as_of_date=scheduled.date(),
                regime=regime,
                confidence=_classification_confidence(
                    regime,
                    len(warning_signals),
                    len(supportive_signals),
                ),
                cycle_stage=cycle_stage,
                fed_stance=fed_stance,
                analyst_buy_threshold=ANALYST_BUY_THRESHOLDS[regime],
                warning_count=len(warning_signals),
                warning_signals=warning_signals,
                supportive_signals=supportive_signals,
                metrics=metrics,
                reasoning=_build_reasoning(
                    regime,
                    cycle_stage,
                    fed_stance,
                    warning_signals,
                    supportive_signals,
                ),
                sectors_to_favor=sectors_to_favor,
                sectors_to_avoid=sectors_to_avoid,
            )
        except MacroWatcherError as exc:
            requested = (
                _normalize_date(as_of_date)
                if as_of_date is not None
                else pd.Timestamp.utcnow().normalize()
            )
            scheduled = _scheduled_date(requested, self.evaluation_weekday)
            cache_key = scheduled.date()
            result = _uncertain_regime(scheduled, str(exc))

        self._weekly_cache[cache_key] = result
        return result

    def evaluate_series(
        self,
        series_by_id: Mapping[str, pd.Series],
        as_of_date: str | date | pd.Timestamp | None = None,
    ) -> MacroRegime:
        """Classify a FRED series mapping without requiring caller-side joins."""
        if as_of_date is not None:
            cached = self._cached_result(as_of_date)
            if cached is not None:
                return cached
        try:
            frame = macro_series_to_frame(series_by_id)
        except ValueError:
            frame = pd.DataFrame()
        return self.evaluate(frame, as_of_date=as_of_date)

    def set_macro_series(self, series_by_id: Mapping[str, pd.Series]) -> MacroWatcherAgent:
        """Store pre-fetched FRED series so graph state only needs bar_date."""
        self._series_by_id = dict(series_by_id)
        self._macro_data = None
        self.clear_cache()
        return self

    def set_macro_data(self, macro_data: pd.DataFrame) -> MacroWatcherAgent:
        """Store a pre-joined macro frame so graph state only needs bar_date."""
        self._macro_data = macro_data.copy()
        self._series_by_id = None
        self.clear_cache()
        return self

    def get_regime(self, as_of_date: str | date | pd.Timestamp) -> MacroRegime:
        """Classify using macro data owned by this watcher."""
        if self._macro_data is not None:
            return self.evaluate(self._macro_data, as_of_date=as_of_date)
        if self._series_by_id is not None:
            return self.evaluate_series(self._series_by_id, as_of_date=as_of_date)
        raise MacroWatcherError(
            "MacroWatcherAgent has no stored macro data. Call set_macro_series() "
            "or set_macro_data(), or pass macro_series through the compatibility path."
        )

    def clear_cache(self) -> None:
        self._weekly_cache.clear()

    def _cached_result(
        self,
        as_of_date: str | date | pd.Timestamp,
    ) -> MacroRegime | None:
        requested = _normalize_date(as_of_date)
        scheduled = _scheduled_date(requested, self.evaluation_weekday)
        return self._weekly_cache.get(scheduled.date())


def _prepare_macro_frame(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise MacroWatcherError("macro_data cannot be empty.")

    prepared = frame.copy()
    prepared.columns = [str(column).strip().upper() for column in prepared.columns]
    missing = set(REQUIRED_MACRO_SERIES) - set(prepared.columns)
    if missing:
        raise MacroWatcherError(
            f"Missing required macro series: {sorted(missing)}."
        )

    prepared.index = pd.to_datetime(prepared.index, errors="coerce")
    if prepared.index.isna().any():
        raise MacroWatcherError("macro_data contains invalid dates.")
    prepared = prepared.loc[~prepared.index.duplicated(keep="last")].sort_index()
    prepared = prepared.loc[:, list(REQUIRED_MACRO_SERIES)]

    raw_source = frame.attrs.get("raw_macro_frame")
    if raw_source is not None:
        raw = raw_source.copy()
        raw.columns = [str(column).strip().upper() for column in raw.columns]
        raw.index = pd.to_datetime(raw.index, errors="coerce")
        raw = raw.loc[~raw.index.duplicated(keep="last")].sort_index()
        raw = raw.loc[:, list(REQUIRED_MACRO_SERIES)]
        raw = raw.apply(pd.to_numeric, errors="coerce")
    else:
        raw = prepared.apply(pd.to_numeric, errors="coerce")

    numeric = prepared.apply(pd.to_numeric, errors="coerce")
    filled = numeric.ffill()
    filled.attrs["raw_macro_frame"] = raw
    return filled

def _stale_macro_signals(frame: pd.DataFrame, scheduled: pd.Timestamp) -> list[str]:
    raw = frame.attrs.get("raw_macro_frame", frame)
    stale: list[str] = []
    for series_id in REQUIRED_MACRO_SERIES:
        history = raw.loc[raw.index <= scheduled, series_id].dropna()
        if history.empty:
            stale.append(f"{series_id} has no observation by {scheduled.date()}.")
            continue
        last_date = pd.Timestamp(history.index[-1]).normalize()
        age_days = int((scheduled - last_date).days)
        threshold = SERIES_STALENESS_DAYS[series_id]
        if age_days > threshold:
            stale.append(
                f"{series_id} latest observation is {age_days} days old "
                f"(threshold {threshold})."
            )
    return stale


def _uncertain_regime(
    scheduled: pd.Timestamp,
    reason: str,
    warning_signals: list[str] | None = None,
) -> MacroRegime:
    warnings = warning_signals or [reason]
    return MacroRegime(
        as_of_date=scheduled.date(),
        regime="UNCERTAIN",
        confidence=UNCERTAIN_CONFIDENCE,
        cycle_stage="contraction",
        fed_stance="neutral",
        analyst_buy_threshold=ANALYST_BUY_THRESHOLDS["UNCERTAIN"],
        warning_count=len(warnings),
        warning_signals=warnings,
        supportive_signals=[],
        metrics={},
        reasoning=f"Macro regime set to UNCERTAIN because {reason}",
        sectors_to_favor=["Consumer Staples", "Health Care", "Utilities"],
        sectors_to_avoid=["Consumer Discretionary", "Industrials"],
    )

def _derive_metrics(
    frame: pd.DataFrame,
    observation_date: pd.Timestamp,
) -> dict[str, float]:
    current = frame.loc[observation_date]
    fed_funds = _finite_value(current["FEDFUNDS"], "FEDFUNDS")
    cpi = _finite_value(current["CPIAUCSL"], "CPIAUCSL")
    unemployment = _finite_value(current["UNRATE"], "UNRATE")
    yield_spread = _finite_value(current["T10Y2Y"], "T10Y2Y")
    vix = _finite_value(current["VIXCLS"], "VIXCLS")
    real_gdp = _finite_value(current["GDPC1"], "GDPC1")

    fed_3m = _historical_value(
        frame["FEDFUNDS"],
        observation_date - pd.DateOffset(months=3),
        "FEDFUNDS three-month comparison",
    )
    cpi_12m = _historical_value(
        frame["CPIAUCSL"],
        observation_date - pd.DateOffset(years=1),
        "CPIAUCSL annual comparison",
    )
    unemployment_3m = _historical_value(
        frame["UNRATE"],
        observation_date - pd.DateOffset(months=3),
        "UNRATE three-month comparison",
    )
    gdp_12m = _historical_value(
        frame["GDPC1"],
        observation_date - pd.DateOffset(years=1),
        "GDPC1 annual comparison",
    )
    if cpi_12m == 0 or gdp_12m == 0:
        raise MacroWatcherError("CPI and GDP comparison values must be non-zero.")

    return {
        "fed_funds_rate": fed_funds,
        "fed_funds_change_3m": fed_funds - fed_3m,
        "cpi_yoy_pct": (cpi / cpi_12m - 1) * 100,
        "unemployment_rate": unemployment,
        "unemployment_change_3m": unemployment - unemployment_3m,
        "yield_curve_spread": yield_spread,
        "vix": vix,
        "real_gdp": real_gdp,
        "real_gdp_yoy_pct": (real_gdp / gdp_12m - 1) * 100,
    }


def _assess_signals(
    metrics: Mapping[str, float],
) -> tuple[list[str], list[str]]:
    warnings: list[str] = []
    supportive: list[str] = []

    spread = metrics["yield_curve_spread"]
    if spread < 0:
        warnings.append(f"Yield curve inverted at {spread:.2f} percentage points.")
    elif spread >= 0.50:
        supportive.append(f"Yield curve positively sloped at {spread:.2f} points.")

    vix = metrics["vix"]
    if vix >= 25:
        warnings.append(f"VIX elevated at {vix:.1f}.")
    elif vix < 20:
        supportive.append(f"VIX contained at {vix:.1f}.")

    unemployment_change = metrics["unemployment_change_3m"]
    if unemployment_change >= 0.30:
        warnings.append(
            f"Unemployment rose {unemployment_change:.2f} points in three months."
        )
    elif unemployment_change <= 0:
        supportive.append(
            f"Unemployment was stable or falling over three months "
            f"({unemployment_change:+.2f})."
        )

    inflation = metrics["cpi_yoy_pct"]
    if inflation >= 4:
        warnings.append(f"CPI inflation elevated at {inflation:.2f}% year over year.")
    elif 1 <= inflation <= 3:
        supportive.append(f"CPI inflation is contained at {inflation:.2f}%.")

    gdp_growth = metrics["real_gdp_yoy_pct"]
    if gdp_growth <= 0:
        warnings.append(f"Real GDP contracted {gdp_growth:.2f}% year over year.")
    elif gdp_growth >= 1.50:
        supportive.append(f"Real GDP grew {gdp_growth:.2f}% year over year.")

    fed_change = metrics["fed_funds_change_3m"]
    if fed_change >= 0.50:
        warnings.append(
            f"Fed Funds rose {fed_change:.2f} points in three months."
        )

    return warnings, supportive


def _classify_regime(
    warning_count: int,
    supportive_count: int,
) -> Literal["RISK_ON", "RISK_OFF", "UNCERTAIN"]:
    if warning_count >= 3:
        return "RISK_OFF"
    if warning_count <= 1 and supportive_count >= 3:
        return "RISK_ON"
    return "UNCERTAIN"


def _classify_cycle_stage(
    metrics: Mapping[str, float],
) -> Literal["expansion", "peak", "contraction", "trough"]:
    growth_positive = metrics["real_gdp_yoy_pct"] > 0
    unemployment_rising = metrics["unemployment_change_3m"] > 0

    if growth_positive and not unemployment_rising:
        return "expansion"
    if growth_positive and unemployment_rising:
        return "peak"
    if not growth_positive and unemployment_rising:
        return "contraction"
    return "trough"


def _classify_fed_stance(
    metrics: Mapping[str, float],
) -> Literal["hawkish", "neutral", "dovish"]:
    change = metrics["fed_funds_change_3m"]
    if change >= 0.25:
        return "hawkish"
    if change <= -0.25:
        return "dovish"
    return "neutral"


def _classification_confidence(
    regime: str,
    warning_count: int,
    supportive_count: int,
) -> float:
    if regime == "RISK_OFF":
        return round(min(0.95, 0.55 + 0.08 * warning_count), 2)
    if regime == "RISK_ON":
        return round(min(0.95, 0.55 + 0.07 * supportive_count), 2)
    agreement = min(warning_count, supportive_count)
    return round(min(0.70, 0.55 + 0.05 * agreement), 2)


def _recommend_sectors(
    cycle_stage: str,
    fed_stance: str,
    regime: str,
) -> tuple[list[str], list[str]]:
    cycle_preferences = {
        "expansion": (
            ["Technology", "Consumer Discretionary", "Industrials", "Financials"],
            ["Utilities", "Consumer Staples"],
        ),
        "peak": (
            ["Energy", "Materials", "Health Care"],
            ["Consumer Discretionary", "Real Estate"],
        ),
        "contraction": (
            ["Consumer Staples", "Health Care", "Utilities"],
            ["Financials", "Industrials", "Consumer Discretionary"],
        ),
        "trough": (
            ["Financials", "Industrials", "Consumer Discretionary", "Technology"],
            ["Utilities", "Consumer Staples"],
        ),
    }
    favor, avoid = cycle_preferences[cycle_stage]
    favor = list(favor)
    avoid = list(avoid)

    if regime == "RISK_OFF":
        favor.extend(["Consumer Staples", "Health Care", "Utilities"])
        avoid.extend(["Consumer Discretionary", "Industrials"])
    elif regime == "RISK_ON":
        favor.extend(["Technology", "Industrials", "Consumer Discretionary"])

    if fed_stance == "hawkish":
        avoid.extend(["Real Estate", "Technology"])
    elif fed_stance == "dovish":
        favor.extend(["Real Estate", "Technology"])

    favor = _unique(favor)
    avoid = [sector for sector in _unique(avoid) if sector not in favor]
    return favor, avoid


def _build_reasoning(
    regime: str,
    cycle_stage: str,
    fed_stance: str,
    warnings: list[str],
    supportive: list[str],
) -> str:
    warning_text = " ".join(warnings) if warnings else "No warning signals."
    supportive_text = (
        " ".join(supportive) if supportive else "No supportive signals."
    )
    return (
        f"{regime} from {len(warnings)} coincident warning signal(s), not any "
        f"single threshold. Warnings: {warning_text} Support: {supportive_text} "
        f"Cycle stage: {cycle_stage}. Fed stance: {fed_stance}."
    )


def _historical_value(
    series: pd.Series,
    target_date: pd.Timestamp,
    label: str,
) -> float:
    history = series.loc[series.index <= target_date].dropna()
    if history.empty:
        raise MacroWatcherError(f"Insufficient history for {label}.")
    return _finite_value(history.iloc[-1], label)


def _finite_value(value: object, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise MacroWatcherError(f"{label} is missing or non-numeric.") from exc
    if not math.isfinite(number):
        raise MacroWatcherError(f"{label} must be finite.")
    return number


def _scheduled_date(
    requested: pd.Timestamp,
    evaluation_weekday: int,
) -> pd.Timestamp:
    days_since_evaluation = (requested.weekday() - evaluation_weekday) % 7
    return requested - pd.Timedelta(days=days_since_evaluation)


def _normalize_date(value: str | date | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if pd.isna(timestamp):
        raise ValueError(f"Invalid evaluation date: {value!r}.")
    if timestamp.tzinfo is not None:
        timestamp = timestamp.tz_convert("UTC").tz_localize(None)
    return timestamp.normalize()


def _unique(values: list[str]) -> list[str]:
    return list(dict.fromkeys(values))
