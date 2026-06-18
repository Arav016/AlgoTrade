from __future__ import annotations
from typing import Literal
from pydantic import BaseModel, Field, model_validator

class AnalystSignal(BaseModel):
    agent_role: Literal["analyst"] = Field(default="analyst", frozen=True)
    signal: Literal["BUY", "SELL", "HOLD"]
    confidence: float  
    thesis: str  
    catalyst: str
    invalidation_condition: str
    target_price: float | None
    timeframe_days: int
    supporting_evidence: list[dict] | None = None

class RiskDecision(BaseModel):
    agent_role: Literal["risk_manager"] = Field(default="risk_manager", frozen=True)
    approved: bool
    size_adjustment: float  
    reasoning: str
    stress_scenario: str
    veto_reason: str | None

    @model_validator(mode="after")
    def validate_rejection(self) -> RiskDecision:
        if not self.approved and not self.veto_reason:
            raise ValueError("veto_reason is required when approved=False")
        if not self.approved and self.size_adjustment != 0.0:
            raise ValueError("size_adjustment must be 0.0 when approved=False")
        return self

class MacroRegime(BaseModel):
    agent_role: Literal["macro_watcher"] = Field(default="macro_watcher", frozen=True)
    regime: Literal["RISK_ON", "RISK_OFF", "UNCERTAIN"]
    confidence: float
    reasoning: str
    sectors_to_favor: list[str]
    sectors_to_avoid: list[str]

class ExecutionOrder(BaseModel):
    agent_role: Literal["execution"] = Field(default="execution", frozen=True)
    action: Literal["BUY", "SELL", "HOLD"]
    quantity: float
    order_type: Literal["market", "limit"]
    limit_price: float | None
    sizing_rationale: str
    timing_notes: str
    simulation_mode: bool = True

    @model_validator(mode="after")
    def validate_limit_price(self) -> ExecutionOrder:
        if self.order_type == "limit" and self.limit_price is None:
            raise ValueError("limit_price is required when order_type is 'limit'")
        return self
