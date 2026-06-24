"""OpenRouter provider implementation."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
from loguru import logger

from core.anthropic import iter_provider_stream_error_sse_events
from core.anthropic.native_sse_block_policy import (
    NativeSseBlockPolicyState,
    is_terminal_openrouter_done_event,
    parse_native_sse_event,
    transform_native_sse_block_event,
)
from providers.anthropic_messages import AnthropicMessagesTransport, StreamChunkMode
from providers.base import ProviderConfig
from providers.defaults import OPENROUTER_DEFAULT_BASE
from providers.exceptions import ProviderExhaustedError
from providers.model_listing import (
    ProviderModelInfo,
    extract_openrouter_tool_model_ids,
    extract_openrouter_tool_model_infos,
)
from providers.rate_limit import retryable_upstream_status

from .request import build_request_body

_ANTHROPIC_VERSION = "2023-06-01"
FallbackStep = tuple[str, str | None]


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


class OpenRouterProvider(AnthropicMessagesTransport):
    """OpenRouter provider using the native Anthropic-compatible messages API."""

    stream_chunk_mode: StreamChunkMode = "event"

    def __init__(
        self,
        config: ProviderConfig,
        fallback_chain: list[FallbackStep] | None = None,
        key_labels: dict[str, str] | None = None,
        model_fallback_chain: list[str] | None = None,
    ):
        super().__init__(
            config,
            provider_name="OPENROUTER",
            default_base_url=OPENROUTER_DEFAULT_BASE,
        )
        self._fallback_chain = fallback_chain or [(config.api_key, None)]
        self._key_labels = key_labels or {}
        self._current_key_label: str | None = None
        self._next_key_index: int = 0
        self._key_clients: dict[str, httpx.AsyncClient] = {}
        self._model_fallback_chain = model_fallback_chain or []
        self._model_fallback_index: int = 0
        self._per_model_key_indices: dict[str, int] = {}

    async def cleanup(self) -> None:
        await super().cleanup()
        for client in self._key_clients.values():
            await client.aclose()
        self._key_clients.clear()

    def _client_for_key(self, api_key: str) -> httpx.AsyncClient:
        if api_key not in self._key_clients:
            self._key_clients[api_key] = httpx.AsyncClient(
                base_url=self._base_url,
                proxy=self._config.proxy or None,
                timeout=httpx.Timeout(
                    self._config.http_read_timeout,
                    connect=self._config.http_connect_timeout,
                    read=self._config.http_read_timeout,
                    write=self._config.http_write_timeout,
                ),
            )
        return self._key_clients[api_key]

    def _resolve_models_to_try(self, body: dict) -> list[str]:
        """Return model names to try, extracting from tuples or plain strings."""
        if not self._model_fallback_chain:
            return [body.get("model", "")]
        models: list[str] = []
        for entry in self._model_fallback_chain:
            if isinstance(entry, tuple):
                models.append(entry[1])
            else:
                models.append(str(entry))
        return models

    async def _validated_stream_send(
        self, body: dict, *, req_tag: str
    ) -> httpx.Response:
        """Send request with model-chain then key-rotation fallback.

        Tries each model in the fallback chain first (OpenRouter can proxy any
        model by changing the model name). Within each model, cycles through
        all API keys. Only advances to the next model when all keys for the
        current model are rate-limited.
        """
        models_to_try = self._resolve_models_to_try(body)

        last_error: Exception | None = None
        n_models = len(models_to_try)
        start_model_idx = self._model_fallback_index % n_models if n_models > 0 else 0

        for model_step in range(n_models):
            model_idx = (start_model_idx + model_step) % n_models
            model_name = models_to_try[model_idx]

            try:
                return await self._try_keys_for_model(
                    model_name, body, req_tag, model_idx
                )
            except ProviderExhaustedError as e:
                last_error = e
                self._model_fallback_index = (model_idx + 1) % n_models
                continue
            except Exception as error:
                status = retryable_upstream_status(error)
                if status is not None and (status == 429 or 500 <= status <= 599):
                    self._model_fallback_index = (model_idx + 1) % n_models
                    continue
                raise

        self._model_fallback_index = 0
        if last_error:
            raise last_error
        raise ProviderExhaustedError(
            "OpenRouter: all models in fallback chain exhausted"
        )

    async def _try_keys_for_model(
        self, model_name: str, body: dict, req_tag: str, model_idx: int
    ) -> httpx.Response:
        """Try each API key for the given model. Raises ProviderExhaustedError if all fail."""
        n = len(self._fallback_chain)
        key_start = self._per_model_key_indices.get(model_name, 0)

        for step_index in range(n):
            chain_index = (key_start + step_index) % n
            api_key, _ = self._fallback_chain[chain_index]

            step_body = dict(body)
            step_body["model"] = model_name

            client = self._client_for_key(api_key)
            headers = {
                "Accept": "text/event-stream",
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "anthropic-version": _ANTHROPIC_VERSION,
            }
            request = client.build_request(
                "POST", "/messages", json=step_body, headers=headers
            )

            try:
                response = await client.send(request, stream=True)
            except Exception as error:
                if _is_chain_retryable(error) and step_index < n - 1:
                    last_error = error
                    continue
                raise

            if response.status_code != 200:
                try:
                    if step_index < n - 1 and (
                        response.status_code == 429
                        or 500 <= response.status_code <= 599
                    ):
                        last_error = httpx.HTTPStatusError(
                            f"{response.status_code}",
                            request=request,
                            response=response,
                        )
                        if not response.is_closed:
                            await response.aclose()
                        continue
                    await self._raise_for_status(response, req_tag=req_tag)
                finally:
                    if not response.is_closed:
                        await response.aclose()
                raise last_error  # pragma: no cover

            label = self._key_labels.get(api_key, "")
            self._current_key_label = label or None
            if step_index == 0:
                if label:
                    logger.info(
                        "OpenRouter {} using key: {} ({})",
                        model_name,
                        _mask_key(api_key),
                        label,
                    )
                else:
                    logger.info(
                        "OpenRouter {} using key: {}", model_name, _mask_key(api_key)
                    )
            else:
                logger.info(
                    "OpenRouter {} fallback to key: {} ({}) step {}/{}",
                    model_name,
                    _mask_key(api_key),
                    label or "unlabeled",
                    step_index + 1,
                    n,
                )
            self._per_model_key_indices[model_name] = (chain_index + 1) % n
            return response

        raise ProviderExhaustedError(
            f"OpenRouter {model_name}: all {n} API key(s) exhausted"
        )

    def _build_request_body(
        self, request: Any, thinking_enabled: bool | None = None
    ) -> dict:
        """Internal helper for tests and direct request dispatch."""
        return build_request_body(
            request,
            thinking_enabled=self._is_thinking_enabled(request, thinking_enabled),
        )

    def _request_headers(self) -> dict[str, str]:
        """Return OpenRouter's Anthropic-compatible messages headers."""
        return {
            "Accept": "text/event-stream",
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "anthropic-version": _ANTHROPIC_VERSION,
        }

    def _model_list_headers(self) -> dict[str, str]:
        """Return OpenRouter's OpenAI-compatible model-list headers."""
        return {"Authorization": f"Bearer {self._api_key}"}

    def _extract_model_ids_from_model_list_payload(
        self, payload: Any
    ) -> frozenset[str]:
        """Only advertise OpenRouter models that can run Claude Code tools."""
        return extract_openrouter_tool_model_ids(
            payload, provider_name=self._provider_name
        )

    def _extract_model_infos_from_model_list_payload(
        self, payload: Any
    ) -> frozenset[ProviderModelInfo]:
        """Advertise OpenRouter tool models with reasoning capability metadata."""
        return extract_openrouter_tool_model_infos(
            payload, provider_name=self._provider_name
        )

    def _new_stream_state(self, request: Any, *, thinking_enabled: bool) -> Any:
        """Create per-stream state for thinking block filtering."""
        return NativeSseBlockPolicyState()

    def _transform_stream_event(
        self,
        event: str,
        state: Any,
        *,
        thinking_enabled: bool,
    ) -> str | None:
        """Drop provider-specific terminal noise and hidden thinking events."""
        if isinstance(state, NativeSseBlockPolicyState):
            event_name, data_text = parse_native_sse_event(event)
            if state.message_stopped or is_terminal_openrouter_done_event(
                event_name, data_text
            ):
                return None
            if event_name == "message_stop":
                state.message_stopped = True

        if isinstance(state, NativeSseBlockPolicyState):
            return transform_native_sse_block_event(
                event, state, thinking_enabled=thinking_enabled
            )
        return event

    def _emit_error_events(
        self,
        *,
        request: Any,
        input_tokens: int,
        error_message: str,
        sent_any_event: bool,
    ) -> Iterator[str]:
        """Emit the Anthropic SSE error shape expected by Claude clients."""
        yield from iter_provider_stream_error_sse_events(
            request=request,
            input_tokens=input_tokens,
            error_message=error_message,
            sent_any_event=sent_any_event,
            log_raw_sse_events=self._config.log_raw_sse_events,
        )
