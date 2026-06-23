from __future__ import annotations
from datetime import date, datetime
from typing import Literal
from pydantic import BaseModel, Field, model_validator


class TechnicalIndicators(BaseModel):
    rsi_14: float
    macd: float
    macd_signal: float
    macd_histogram: float
    bollinger_middle: float
    bollinger_upper: float
    bollinger_lower: float
    bollinger_width: float
    bb_pct: float
    ema_20: float
    ema_50: float
    atr_14: float
    obv: float
    volume_sma_20: float
    volume_ratio: float


class MarketSnapshot(BaseModel):
    symbol: str
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    adj_close: float | None = None
    volume: float
    return_1d: float
    return_5d: float
    indicators: TechnicalIndicators


class AnalystEvidence(BaseModel):
    category: Literal["technical", "earnings", "fundamental", "macro"]
    observation: str
    implication: str


class AnalystSignal(BaseModel):
    agent_role: Literal["analyst"] = Field(default="analyst", frozen=True)
    signal: Literal["BUY", "SELL", "HOLD"]
    confidence: float = Field(ge=0.0, le=1.0)
    thesis: str
    catalyst: str
    invalidation_condition: str
    target_price: float | None = Field(default=None, gt=0)
    timeframe_days: int = Field(ge=1)
    supporting_evidence: list[AnalystEvidence] = Field(min_length=1)

class RiskDecision(BaseModel):
    agent_role: Literal["risk_manager"] = Field(default="risk_manager", frozen=True)
    approved: bool
    size_adjustment: Literal[0.0, 0.3, 0.5, 1.0]
    reasoning: str
    stress_scenario: str
    veto_reason: str | None

    @model_validator(mode="after")
    def validate_rejection(self) -> RiskDecision:
        if not self.approved and not self.veto_reason:
            raise ValueError("veto_reason is required when approved=False")
        if not self.approved and self.size_adjustment != 0.0:
            raise ValueError("size_adjustment must be 0.0 when approved=False")
        if self.approved and self.veto_reason:
            raise ValueError("veto_reason must be None when approved=True")
        return self


class MacroRegime(BaseModel):
    agent_role: Literal["macro_watcher"] = Field(default="macro_watcher", frozen=True)
    as_of_date: date
    regime: Literal["RISK_ON", "RISK_OFF", "UNCERTAIN"]
    confidence: float = Field(ge=0.0, le=1.0)
    cycle_stage: Literal["expansion", "peak", "contraction", "trough"]
    fed_stance: Literal["hawkish", "neutral", "dovish"]
    analyst_buy_threshold: float = Field(ge=0.0, le=1.0)
    warning_count: int = Field(ge=0)
    warning_signals: list[str]
    supportive_signals: list[str]
    metrics: dict[str, float]
    reasoning: str
    sectors_to_favor: list[str]
    sectors_to_avoid: list[str]


class ExecutionOrder(BaseModel):
    agent_role: Literal["execution"] = Field(default="execution", frozen=True)
    action: Literal["BUY", "SELL", "HOLD"]
    quantity: float = Field(ge=0.0)
    order_type: Literal["market", "limit"]
    limit_price: float | None = Field(default=None, gt=0)
    sizing_rationale: str
    timing_notes: str
    simulation_mode: bool = True

    @model_validator(mode="after")
    def validate_order_shape(self) -> ExecutionOrder:
        if self.action == "HOLD" and self.quantity != 0.0:
            raise ValueError("quantity must be 0.0 when action is HOLD")
        if self.action != "HOLD" and self.quantity <= 0.0:
            raise ValueError("quantity must be positive for BUY or SELL orders")
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("limit_price is required when order_type is 'limit'")
        if self.order_type == "market" and self.limit_price is not None:
            raise ValueError("limit_price must be None when order_type is 'market'")
        return self
