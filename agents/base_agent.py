from __future__ import annotations

import os
from time import perf_counter
from typing import Any, Generic, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel


OutputT = TypeVar("OutputT", bound=BaseModel)


class AgentExecutionError(RuntimeError):
    """Raised when an agent cannot produce a validated structured response."""


class BaseAgent(Generic[OutputT]):
    """Shared OpenAI structured-output execution for all LLM agents."""

    def __init__(
        self,
        *,
        output_model: type[OutputT],
        system_prompt: str,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv(override=False)
        self.output_model = output_model
        self.system_prompt = system_prompt.strip()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5-mini")
        self._client = client
        self.last_latency_ms: float | None = None

    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:
                raise AgentExecutionError(
                    "The openai package is required to run an LLM agent. "
                    "Install the project requirements first."
                ) from exc
            self._client = OpenAI()
        return self._client

    def run(self, context: str) -> OutputT:
        """Send context to the model and return a validated Pydantic output."""
        if not context.strip():
            raise ValueError("Agent context cannot be empty.")

        started = perf_counter()
        try:
            response = self.client.responses.parse(
                model=self.model,
                input=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": context},
                ],
                text_format=self.output_model,
            )
        except Exception as exc:
            raise AgentExecutionError(
                f"{type(self).__name__} failed to obtain a model response."
            ) from exc
        finally:
            self.last_latency_ms = (perf_counter() - started) * 1000

        parsed = getattr(response, "output_parsed", None)
        if parsed is None:
            raise AgentExecutionError(
                f"{type(self).__name__} returned no structured output."
            )
        if isinstance(parsed, self.output_model):
            return parsed
        try:
            return self.output_model.model_validate(parsed)
        except Exception as exc:
            raise AgentExecutionError(
                f"{type(self).__name__} returned invalid structured output."
            ) from exc

