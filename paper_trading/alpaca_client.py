from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from dotenv import load_dotenv

from agent_schema import ExecutionOrder

PAPER_TRADING_ENV_FLAG = "RUN_ALPACA_PAPER_TRADING"
DEFAULT_PAPER_BASE_URL = "https://paper-api.alpaca.markets/v2"


class AlpacaAPIError(RuntimeError):
    """Raised when Alpaca paper API configuration or requests fail."""


@dataclass(frozen=True)
class AlpacaSubmitResult:
    """Normalized order submission result returned by AlpacaPaperClient."""

    submitted: bool
    symbol: str
    action: str
    quantity: float
    order_id: str | None
    status: str | None
    raw: dict[str, Any]


class AlpacaPaperClient:
    """Small REST wrapper for Alpaca's paper-trading API."""

    def __init__(
        self,
        api_key: str,
        secret_key: str,
        base_url: str = DEFAULT_PAPER_BASE_URL,
        timeout_seconds: float = 30.0,
    ) -> None:
        if not api_key.strip() or not secret_key.strip():
            raise AlpacaAPIError("Alpaca API key and secret key are required.")
        self.api_key = api_key.strip()
        self.secret_key = secret_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = float(timeout_seconds)

    @classmethod
    def from_env(cls, require_enabled: bool = True) -> AlpacaPaperClient:
        """Build a client from .env/environment values."""
        load_dotenv(override=False)
        if require_enabled and os.getenv(PAPER_TRADING_ENV_FLAG, "0") != "1":
            raise AlpacaAPIError(
                f"Set {PAPER_TRADING_ENV_FLAG}=1 before starting Alpaca paper trading."
            )
        api_key = os.getenv("ALPACA_API_KEY") or os.getenv("APCA_API_KEY_ID") or ""
        secret_key = os.getenv("ALPACA_SECRET_KEY") or os.getenv("APCA_API_SECRET_KEY") or ""
        base_url = os.getenv("ALPACA_PAPER_BASE_URL", DEFAULT_PAPER_BASE_URL)
        timeout = float(os.getenv("ALPACA_TIMEOUT_SECONDS", "30"))
        return cls(api_key, secret_key, base_url=base_url, timeout_seconds=timeout)

    def get_account(self) -> dict[str, Any]:
        return self._request("GET", "/account")

    def list_positions(self) -> list[dict[str, Any]]:
        payload = self._request("GET", "/positions")
        if not isinstance(payload, list):
            raise AlpacaAPIError("Alpaca /positions response was not a list.")
        return payload

    def get_clock(self) -> dict[str, Any]:
        return self._request("GET", "/clock")

    def submit_order(
        self,
        symbol: str,
        order: ExecutionOrder,
        time_in_force: str = "day",
    ) -> AlpacaSubmitResult:
        """Submit an ExecutionOrder to Alpaca paper trading."""
        symbol_key = symbol.strip().upper()
        if order.action == "HOLD" or order.quantity <= 0.0:
            return AlpacaSubmitResult(False, symbol_key, order.action, 0.0, None, None, {})

        body: dict[str, Any] = {
            "symbol": symbol_key,
            "side": order.action.lower(),
            "type": order.order_type,
            "qty": _quantity_value(order.quantity),
            "time_in_force": time_in_force,
        }
        if order.order_type == "limit":
            body["limit_price"] = _price_value(order.limit_price)

        raw = self._request("POST", "/orders", body=body)
        if not isinstance(raw, dict):
            raise AlpacaAPIError("Alpaca /orders response was not an object.")
        return AlpacaSubmitResult(
            submitted=True,
            symbol=symbol_key,
            action=order.action,
            quantity=order.quantity,
            order_id=str(raw.get("id")) if raw.get("id") is not None else None,
            status=str(raw.get("status")) if raw.get("status") is not None else None,
            raw=raw,
        )

    def _request(
        self,
        method: str,
        path: str,
        body: dict[str, Any] | None = None,
        query: dict[str, Any] | None = None,
    ) -> Any:
        url = f"{self.base_url}{path}"
        if query:
            url = f"{url}?{urlencode(query)}"
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = Request(url, data=data, method=method.upper())
        request.add_header("APCA-API-KEY-ID", self.api_key)
        request.add_header("APCA-API-SECRET-KEY", self.secret_key)
        request.add_header("Accept", "application/json")
        if body is not None:
            request.add_header("Content-Type", "application/json")
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                raw = response.read().decode("utf-8")
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise AlpacaAPIError(f"Alpaca API {method} {path} failed: {exc.code} {detail}") from exc
        except URLError as exc:
            raise AlpacaAPIError(f"Alpaca API {method} {path} failed: {exc.reason}") from exc
        return json.loads(raw) if raw else {}


def _quantity_value(quantity: float) -> str:
    if float(quantity).is_integer():
        return str(int(quantity))
    return f"{quantity:.8f}".rstrip("0").rstrip(".")


def _price_value(price: float | None) -> str:
    if price is None:
        raise AlpacaAPIError("limit_price is required for limit orders.")
    return f"{float(price):.2f}"