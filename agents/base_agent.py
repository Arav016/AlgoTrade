from __future__ import annotations

import os
from time import perf_counter
from typing import Any, Generic, TypeVar

from dotenv import load_dotenv
from pydantic import BaseModel


OutputT = TypeVar("OutputT", bound=BaseModel)
DEFAULT_LLM_MODEL = "gpt-5-mini"
DEFAULT_LLM_TIMEOUT_SECONDS = 60.0


class AgentExecutionError(RuntimeError):
    """Raised when an agent cannot produce a validated structured response."""


class BaseAgent(Generic[OutputT]):
    """Shared structured-output execution for all LLM agents."""

    def __init__(
        self,
        output_model: type[OutputT],
        system_prompt: str,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv(override=False)
        self.output_model = output_model
        self.system_prompt = system_prompt.strip()
        self.provider = _llm_provider()
        self.model = _resolve_model(
            requested_model=model,
            allow_test_model=client is not None,
        )
        self.structured_api = _structured_api(
            self.provider,
            explicit_client=client is not None,
        )
        self._client = client
        self.last_latency_ms: float | None = None

    def client(self) -> Any:
        if self._client is None:
            self._client = create_llm_client(self.provider)
        return self._client

    def run(self, context: str) -> OutputT:
        """Send context to the model and return a validated Pydantic output."""
        if not context.strip():
            raise ValueError("Agent context cannot be empty.")

        started = perf_counter()
        try:
            response = self._run_structured_request(context)
        except Exception as exc:
            raise AgentExecutionError(
                f"{type(self).__name__} failed to obtain a model response."
            ) from exc
        finally:
            self.last_latency_ms = (perf_counter() - started) * 1000

        parsed = _extract_parsed_output(response)
        if isinstance(parsed, self.output_model):
            return parsed
        try:
            return self.output_model.model_validate(parsed)
        except Exception as exc:
            raise AgentExecutionError(
                f"{type(self).__name__} returned invalid structured output."
            ) from exc

    def _run_structured_request(self, context: str) -> Any:
        client = self.client()
        has_chat_parse = hasattr(client, "beta") and hasattr(client.beta, "chat")
        has_responses_parse = hasattr(client, "responses")

        if self.structured_api == "chat_completions" and has_chat_parse:
            return client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": context},
                ],
                response_format=self.output_model,
            )
        if has_responses_parse:
            return client.responses.parse(
                model=self.model,
                input=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": context},
                ],
                text_format=self.output_model,
            )
        if has_chat_parse:
            return client.beta.chat.completions.parse(
                model=self.model,
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": context},
                ],
                response_format=self.output_model,
            )
        raise AgentExecutionError(
            "LLM client must expose responses.parse or beta.chat.completions.parse."
        )


def create_llm_client(provider: str | None = None) -> Any:
    """Create the configured LLM client from .env settings."""
    load_dotenv(override=False)
    normalized = _normalize_provider(provider or _llm_provider())
    try:
        from openai import AzureOpenAI, OpenAI
    except ImportError as exc:
        raise AgentExecutionError(
            "The openai package is required to run an LLM agent. "
            "Install the project requirements first."
        ) from exc

    timeout = _llm_timeout_seconds()

    if normalized == "azure_openai":
        endpoint = _required_env("AZURE_OPENAI_ENDPOINT")
        api_key = _required_env("AZURE_OPENAI_API_KEY")
        return OpenAI(
            api_key=api_key,
            base_url=_azure_base_url(endpoint),
            timeout=timeout,
        )

    if normalized == "azure_openai_deployment":
        endpoint = _required_env("AZURE_OPENAI_ENDPOINT")
        api_key = _required_env("AZURE_OPENAI_API_KEY")
        api_version = _required_env("AZURE_OPENAI_API_VERSION")
        return AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=api_version,
            timeout=timeout,
        )

    if normalized == "openrouter":
        api_key = _required_env("OPENROUTER_API_KEY")
        base_url = os.getenv("OPENROUTER_BASE_URL") or os.getenv("OPENAI_BASE_URL")
        return OpenAI(
            api_key=api_key,
            base_url=base_url or "https://openrouter.ai/api/v1",
            timeout=timeout,
        )

    api_key = _required_env("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL")
    if base_url:
        return OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
    return OpenAI(api_key=api_key, timeout=timeout)



def _llm_timeout_seconds() -> float:
    raw = os.getenv("LLM_TIMEOUT_SECONDS")
    if raw is None or not raw.strip():
        return DEFAULT_LLM_TIMEOUT_SECONDS
    try:
        timeout = float(raw)
    except ValueError as exc:
        raise AgentExecutionError("LLM_TIMEOUT_SECONDS must be a number.") from exc
    if timeout <= 0:
        raise AgentExecutionError("LLM_TIMEOUT_SECONDS must be positive.")
    return timeout

def _llm_provider() -> str:
    return _normalize_provider(os.getenv("LLM_PROVIDER") or "openai")


def _normalize_provider(provider: str) -> str:
    normalized = provider.strip().lower().replace("-", "_")
    aliases = {
        "azure": "azure_openai",
        "azure_openai": "azure_openai",
        "azure_inference": "azure_openai",
        "azure_ai": "azure_openai",
        "azure_openai_deployment": "azure_openai_deployment",
        "openrouter": "openrouter",
        "openai": "openai",
    }
    if normalized not in aliases:
        raise AgentExecutionError(
            "LLM_PROVIDER must be one of: openai, openrouter, azure_openai, "
            "azure_openai_deployment."
        )
    return aliases[normalized]


def _resolve_model(
    requested_model: str | None = None,
    allow_test_model: bool = False,
) -> str:
    """Resolve the project model.

    Production agents intentionally use one model only: gpt-5-mini. Unit tests
    can pass an explicit fake model when they also pass a fake client.
    """
    model = (requested_model or DEFAULT_LLM_MODEL).strip()
    if not model:
        raise AgentExecutionError("LLM model cannot be empty.")
    if model == DEFAULT_LLM_MODEL:
        return model
    if allow_test_model:
        return model
    raise AgentExecutionError(
        f"This project is configured to use only {DEFAULT_LLM_MODEL}. "
        "Remove model overrides from .env or constructor calls."
    )


def _structured_api(provider: str, explicit_client: bool = False) -> str:
    configured = os.getenv("LLM_STRUCTURED_API")
    if configured:
        normalized = configured.strip().lower().replace("-", "_")
    elif provider in {"azure_openai", "azure_openai_deployment"} and not explicit_client:
        normalized = "chat_completions"
    else:
        normalized = "responses"
    aliases = {
        "responses": "responses",
        "response": "responses",
        "chat": "chat_completions",
        "chat_completions": "chat_completions",
        "chat_completion": "chat_completions",
    }
    if normalized not in aliases:
        raise AgentExecutionError(
            "LLM_STRUCTURED_API must be either responses or chat_completions."
        )
    return aliases[normalized]


def _azure_base_url(endpoint: str) -> str:
    normalized = endpoint.strip().rstrip("/")
    if not normalized:
        raise AgentExecutionError("AZURE_OPENAI_ENDPOINT cannot be empty.")
    if normalized.endswith("/openai/v1"):
        return normalized
    return f"{normalized}/openai/v1"


def _extract_parsed_output(response: Any) -> Any:
    parsed = getattr(response, "output_parsed", None)
    if parsed is not None:
        return parsed

    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        parsed = getattr(message, "parsed", None)
        if parsed is not None:
            return parsed

    raise AgentExecutionError("LLM response returned no structured parsed output.")


def _required_env(name: str) -> str:
    value = os.getenv(name)
    if value is None or not value.strip():
        raise AgentExecutionError(f"Missing required environment variable: {name}.")
    return value.strip()