"""Google AI Studio Gemini provider (OpenAI-compatible chat completions)."""

from __future__ import annotations

import time
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import httpx
from loguru import logger
from openai import AsyncOpenAI

from providers.base import BaseProvider, ProviderConfig
from providers.defaults import GEMINI_DEFAULT_BASE
from providers.exceptions import ProviderExhaustedError
from providers.openai_compat import OpenAIChatTransport
from providers.rate_limit import retryable_upstream_status

from .request import build_request_body

_MAX_TOOL_CALL_EXTRA_CONTENT_CACHE = 4096

FallbackStep = tuple[str, str | None]


class GeminiProvider(OpenAIChatTransport):
    """Gemini API using ``https://generativelanguage.googleapis.com/v1beta/openai/``."""

    def __init__(
        self,
        config: ProviderConfig,
        fallback_chain: list[FallbackStep] | None = None,
        key_labels: dict[str, str] | None = None,
        model_fallback_chain: list[tuple[str | None, str]] | None = None,
        settings: Any = None,
        sub_provider_factory: Callable[[str], BaseProvider] | None = None,
    ):
        super().__init__(
            config,
            provider_name="GEMINI",
            base_url=config.base_url or GEMINI_DEFAULT_BASE,
            api_key=config.api_key,
        )
        self._tool_call_extra_content_by_id: dict[str, dict[str, Any]] = {}
        self._fallback_chain = fallback_chain or [(config.api_key, None)]
        self._key_labels = key_labels or {}
        self._current_key_label: str | None = None
        self._key_clients: dict[str, AsyncOpenAI] = {}
        self._next_key_index: int = 0
        self._model_fallback_chain = model_fallback_chain or []
        self._model_fallback_index: int = 0
        self._per_model_key_indices: dict[str, int] = {}
        self._settings = settings
        self._sub_provider_factory = sub_provider_factory
        self._cached_sub_providers: dict[str, BaseProvider] = {}

    async def cleanup(self) -> None:
        await super().cleanup()
        for client in self._key_clients.values():
            await client.close()
        self._key_clients.clear()
        for sub in self._cached_sub_providers.values():
            await sub.cleanup()
        self._cached_sub_providers.clear()

    def _client_for_key(self, api_key: str) -> AsyncOpenAI:
        if api_key not in self._key_clients:
            http_client = None
            if self._config.proxy:
                http_client = httpx.AsyncClient(
                    proxy=self._config.proxy,
                    timeout=httpx.Timeout(
                        self._config.http_read_timeout,
                        connect=self._config.http_connect_timeout,
                        read=self._config.http_read_timeout,
                        write=self._config.http_write_timeout,
                    ),
                )
            self._key_clients[api_key] = AsyncOpenAI(
                api_key=api_key,
                base_url=self._base_url,
                max_retries=0,
                timeout=httpx.Timeout(
                    self._config.http_read_timeout,
                    connect=self._config.http_connect_timeout,
                    read=self._config.http_read_timeout,
                    write=self._config.http_write_timeout,
                ),
                http_client=http_client,
            )
        return self._key_clients[api_key]

    def _record_tool_call_extra_content(
        self, tool_call_id: str, extra_content: dict[str, Any]
    ) -> None:
        if (
            tool_call_id not in self._tool_call_extra_content_by_id
            and len(self._tool_call_extra_content_by_id)
            >= _MAX_TOOL_CALL_EXTRA_CONTENT_CACHE
        ):
            self._tool_call_extra_content_by_id.pop(
                next(iter(self._tool_call_extra_content_by_id))
            )
        self._tool_call_extra_content_by_id[tool_call_id] = deepcopy(extra_content)

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        return build_request_body(
            request,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
            tool_call_extra_content_by_id=self._tool_call_extra_content_by_id,
        )

    async def _create_stream(self, body: dict) -> tuple[Any, dict]:
        # Determine which models to try
        if self._model_fallback_chain:
            models_to_try = self._model_fallback_chain
        else:
            models_to_try = [(None, body.get("model", ""))]

        last_error: Exception | None = None
        n_models = len(models_to_try)
        start_model_idx = self._model_fallback_index % n_models if n_models > 0 else 0

        for model_step in range(n_models):
            model_idx = (start_model_idx + model_step) % n_models
            provider_id, model_name = models_to_try[model_idx]

            # Cross-provider fallback: delegate to sub-provider
            if provider_id and provider_id != "gemini":
                try:
                    result = await self._delegate_to_sub_provider(
                        provider_id, model_name, body
                    )
                    self._model_fallback_index = model_idx
                    return result
                except ProviderExhaustedError:
                    self._model_fallback_index = (model_idx + 1) % n_models
                    continue

            # Same-provider: try each key for this model
            try:
                return await self._try_keys_for_model(model_name, body, model_idx)
            except ProviderExhaustedError as e:
                last_error = e
                self._model_fallback_index = (model_idx + 1) % n_models
                continue
            except Exception as error:
                if _is_chain_retryable(error):
                    self._model_fallback_index = (model_idx + 1) % n_models
                    continue
                raise

        self._model_fallback_index = 0
        if last_error:
            raise last_error
        raise ProviderExhaustedError("Gemini: all models in fallback chain exhausted")

    async def _try_keys_for_model(
        self, model_name: str, body: dict, model_idx: int
    ) -> tuple[Any, dict]:
        """Try each API key for the given model. Raises ProviderExhaustedError if all keys fail."""
        n = len(self._fallback_chain)
        key_start = self._per_model_key_indices.get(model_name, 0)

        for step_index in range(n):
            chain_index = (key_start + step_index) % n
            api_key, _ = self._fallback_chain[chain_index]

            if step_index > 0:
                logger.info(
                    "Gemini fallback key: step {}/{} for model {}",
                    step_index + 1,
                    n,
                    model_name,
                )

            client = self._client_for_key(api_key)
            step_body = dict(body)
            step_body["model"] = model_name

            try:
                create_body = self._prepare_create_body(step_body)
                stream = await self._global_rate_limiter.execute_with_retry(
                    client.chat.completions.create, **create_body, stream=True
                )
                label = self._key_labels.get(api_key, "")
                self._current_key_label = label or None
                if step_index == 0:
                    if label:
                        logger.info(
                            "Gemini {} using key: {} ({})",
                            model_name,
                            _mask_key(api_key),
                            label,
                        )
                    else:
                        logger.info(
                            "Gemini {} using key: {}", model_name, _mask_key(api_key)
                        )
                else:
                    logger.info(
                        "Gemini {} fallback to key: {} ({}) step {}/{}",
                        model_name,
                        _mask_key(api_key),
                        label or "unlabeled",
                        step_index + 1,
                        n,
                    )
                self._per_model_key_indices[model_name] = (chain_index + 1) % n
                return stream, step_body
            except Exception as error:
                if _is_chain_retryable(error) and step_index < n - 1:
                    last_error = error
                    self._global_rate_limiter._blocked_until = time.monotonic()
                    continue
                raise

        raise ProviderExhaustedError(
            f"Gemini {model_name}: all {n} API key(s) exhausted"
        )

    async def _delegate_to_sub_provider(
        self, provider_id: str, model_name: str, body: dict
    ) -> tuple[Any, dict]:
        """Create (or reuse) a sub-provider and delegate the request to it."""
        if provider_id not in self._cached_sub_providers:
            if not self._sub_provider_factory:
                raise ProviderExhaustedError(
                    f"Cannot delegate to {provider_id}: no sub_provider_factory available"
                )
            sub = self._sub_provider_factory(provider_id)
            self._cached_sub_providers[provider_id] = sub

        sub = self._cached_sub_providers[provider_id]
        step_body = dict(body)
        step_body["model"] = model_name

        # Only delegate to OpenAI-compatible sub-providers
        if hasattr(sub, "_create_stream"):
            logger.info("Model fallback: delegating to {}/{}", provider_id, model_name)
            try:
                stream, result_body = await sub._create_stream(step_body)
                return stream, result_body
            except ProviderExhaustedError:
                raise
            except Exception as error:
                if _is_chain_retryable(error):
                    raise ProviderExhaustedError(
                        f"{provider_id}/{model_name}: key exhausted"
                    ) from error
                raise

        raise ProviderExhaustedError(
            f"Cannot delegate to {provider_id}: not an OpenAI-compatible provider"
        )


def _mask_key(api_key: str) -> str:
    """Return masked version of an API key for safe logging."""
    if len(api_key) <= 8:
        return api_key[:4] + "****" if len(api_key) > 4 else "****"
    return api_key[:6] + "****" + api_key[-4:]


def _is_chain_retryable(error: Exception) -> bool:
    """True for 429 rate limits and 5xx server errors that should try the next key."""
    status = retryable_upstream_status(error)
    if status is not None:
        return status == 429 or 500 <= status <= 599
    return False
