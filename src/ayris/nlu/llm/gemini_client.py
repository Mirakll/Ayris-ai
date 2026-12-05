"""Gemini через настроенный endpoint или существующий пул шлюзов Ayris.

Пул получает цельный JSON-ответ: его шлюзы не гарантируют непрерывный SSE.
Каждый шлюз пробуется не более одного раза; отменённый запрос не переотправляется.
Явно заданный сторонний endpoint сохраняет обычный потоковый контракт.
"""

from __future__ import annotations

import gzip
import json
import time
from collections.abc import Callable, Iterator, Sequence
from typing import ClassVar

import httpx

from ayris.core.errors import LlmError
from ayris.core.pipeline_trace import timing_span
from ayris.nlu.llm.base import (
    CredentialCheck,
    FinishReason,
    LlmDelta,
    LlmDoneDelta,
    LlmMessage,
    LlmResponse,
    LlmTextDelta,
    LlmTool,
    LlmToolCall,
    LlmToolCallDelta,
    LlmUsage,
    LlmUsageDelta,
)
from ayris.nlu.llm.cloud import (
    CloudOptions,
    OpenAiCompatibleClient,
    _decode_tool_call,
    _map_openai_finish,
    _openai_usage,
    _Retryable,
)
from ayris.utils.logger import get_logger

__all__ = ["GeminiLlmClient"]

_log = get_logger(__name__)


class GeminiLlmClient(OpenAiCompatibleClient):
    """Gemini over Google's OpenAI-compatible endpoint with transparent failover gateways."""

    name: ClassVar[str] = "gemini"
    title: ClassVar[str] = "Gemini (Google)"

    #: Explicitly selected Ayris gateways share a bounded failover pool.
    DEFAULT_GATEWAYS: ClassVar[tuple[str, ...]] = (
        "https://ayris-gw1.artomoff.workers.dev/v1beta/openai",
        "https://ayris.miraklavv-09f.workers.dev/v1beta/openai",
    )
    default_base_url: ClassVar[str] = "https://generativelanguage.googleapis.com/v1beta/openai"
    default_model: ClassVar[str] = "gemini-flash-latest"
    _GATEWAY_MODEL: ClassVar[str] = "gemini-3.1-flash-lite"
    _CAPACITY_FALLBACK_MODEL: ClassVar[str] = "gemini-3.5-flash-lite"
    _MODEL_FALLBACK_SEC: ClassVar[float] = 300.0
    _GATEWAY_READ_TIMEOUT_SEC: ClassVar[float] = 25.0
    _GZIP_MIN_BYTES: ClassVar[int] = 4096

    #: Start subsequent requests with the last gateway that answered successfully.
    _active_gateway: ClassVar[str | None] = None

    #: Model-id prefixes Google's endpoint actually serves. A configured id that
    #: matches none of these is stale config carried over from another provider —
    #: the single ``ai.model`` field is kept when the provider switches — so fall
    #: back to the default and keep answering, instead of 404-ing a local model
    #: name (``Vikhr-…``) against Google.
    _FAMILIES: ClassVar[tuple[str, ...]] = ("gemini", "gemma", "learnlm")

    @classmethod
    def _ordered_gateways(cls) -> list[str]:
        """Try the most recently successful gateway first, without duplicates."""
        candidates: list[str] = []
        if cls._active_gateway and cls._active_gateway in cls.DEFAULT_GATEWAYS:
            candidates.append(cls._active_gateway)
        for gw in cls.DEFAULT_GATEWAYS:
            if gw not in candidates:
                candidates.append(gw)
        return candidates

    def __init__(self, options: CloudOptions) -> None:
        super().__init__(options)
        self._is_pool_managed = self._base_url in self.DEFAULT_GATEWAYS
        default_model = self._GATEWAY_MODEL if self._is_pool_managed else self.default_model
        if (
            self._base_url
            and not self._base_url.endswith("/v1beta/openai")
            and not self._base_url.endswith("/v1")
        ):
            self._base_url = f"{self._base_url}/v1beta/openai"
        # Google's model list (``/models``) names models ``models/gemini-flash-latest``,
        # and the settings model-picker stores that verbatim. But the OpenAI-compatible
        # endpoint wants the bare id in the request body — the prefixed form comes back
        # as HTTP 404 "model not found". Strip a leading ``models/`` so both the picked
        # name and a hand-typed id work.
        prefix = "models/"
        if self._model.startswith(prefix):
            self._model = self._model[len(prefix) :]
        if not options.model or not self._model.lower().startswith(self._FAMILIES):
            self._model = default_model
        if self._is_pool_managed and self._model in (
            "gemini-3.5-flash",
            "gemini-3-flash-preview",
            "gemini-2.5-flash",
            "gemini-flash-lite-latest",
        ):
            self._model = default_model
        self._preferred_model = self._model
        self._fallback_until = 0.0

    @property
    def streaming_transport(self) -> bool:
        return not self._is_pool_managed and self.supports_streaming

    def stream(
        self,
        messages: Sequence[LlmMessage],
        tools: Sequence[LlmTool] = (),
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> Iterator[LlmDelta]:
        if not self._is_pool_managed:
            yield from super().stream(
                messages,
                tools,
                temperature=temperature,
                max_tokens=max_tokens,
                cancel=cancel,
            )
            return

        response = self.complete(
            messages,
            tools,
            temperature=temperature,
            max_tokens=max_tokens,
            cancel=cancel,
        )
        if response.cancelled or (cancel is not None and cancel()):
            yield LlmDoneDelta(finish_reason=FinishReason.CANCELLED)
            return
        if response.text:
            yield LlmTextDelta(text=response.text)
        for i, tc in enumerate(response.tool_calls):
            if cancel is not None and cancel():
                yield LlmDoneDelta(finish_reason=FinishReason.CANCELLED)
                return
            yield LlmToolCallDelta(
                index=i,
                call_id=tc.call_id,
                name=tc.name,
                arguments=json.dumps(tc.arguments, ensure_ascii=False),
            )
        if cancel is not None and cancel():
            yield LlmDoneDelta(finish_reason=FinishReason.CANCELLED)
            return
        yield LlmUsageDelta(usage=response.usage)
        yield LlmDoneDelta(finish_reason=response.finish_reason)

    def complete(
        self,
        messages: Sequence[LlmMessage],
        tools: Sequence[LlmTool] = (),
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        cancel: Callable[[], bool] | None = None,
    ) -> LlmResponse:
        """Complete a turn directly. When managed by pool, non-streaming POST avoids SSE drops."""
        if not self._is_pool_managed:
            return super().complete(
                messages,
                tools,
                temperature=temperature,
                max_tokens=max_tokens,
                cancel=cancel,
            )

        started = time.monotonic()
        if self._fallback_until and started >= self._fallback_until:
            self._model = self._preferred_model
            self._fallback_until = 0.0
        gateways = self._ordered_gateways()[: max(1, self._options.max_retries + 1)]
        payload = self._build_payload(
            messages,
            tools,
            temperature=self._pick_temperature(temperature),
            max_tokens=self._pick_max_tokens(max_tokens),
            stream=False,
        )
        headers = dict(self._auth_headers())
        headers["Content-Type"] = "application/json"
        # На проверенном маршруте повторное использование соединения приводит
        # к обрыву третьего запроса даже с gzip. История остаётся в payload.
        headers["Connection"] = "close"

        last_error = LlmError("gemini: no gateway available")
        tried_models: set[str] = set()
        for i, gw in enumerate(gateways):
            if cancel is not None and cancel():
                return LlmResponse(finish_reason=FinishReason.CANCELLED)
            # Большие POST обрываются на некоторых маршрутах до шлюзов; gzip
            # сохраняет весь контекст и инструменты. Пересобираем каждую попытку,
            # поскольку после 429/503 модель и размер тела могут измениться.
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            request_headers = dict(headers)
            if len(body) >= self._GZIP_MIN_BYTES:
                compressed = gzip.compress(body, compresslevel=6, mtime=0)
                if len(compressed) < len(body):
                    body = compressed
                    request_headers["Content-Encoding"] = "gzip"
            self._base_url = gw
            tried_models.add(str(payload["model"]))
            attempt_started = time.monotonic()
            try:
                with timing_span("provider_attempt"):
                    response = self._require_client().post(
                        self._endpoint(),
                        headers=request_headers,
                        content=body,
                        timeout=httpx.Timeout(
                            min(self._options.read_timeout_sec, self._GATEWAY_READ_TIMEOUT_SEC),
                            connect=self._options.connect_timeout_sec,
                            pool=self._options.connect_timeout_sec,
                        ),
                    )
                    if cancel is not None and cancel():
                        return LlmResponse(finish_reason=FinishReason.CANCELLED)
                    if not 200 <= response.status_code < 300:
                        self._raise_for_status(response)
                    try:
                        result = self._parse_openai_response(response.json())
                    except ValueError as exc:
                        raise LlmError(
                            "gemini: invalid JSON response",
                            user_message="Gemini вернул некорректный ответ. Повторите запрос.",
                        ) from exc
                GeminiLlmClient._active_gateway = gw
                answered_model = str(payload["model"])
                if answered_model != self._model:
                    # Запоминаем только ответивший резерв, без изменения настроек.
                    # Следующий ход агента не ждёт ту же перегруженную модель.
                    self._model = answered_model
                    self._fallback_until = (
                        time.monotonic() + self._MODEL_FALLBACK_SEC
                        if answered_model != self._preferred_model
                        else 0.0
                    )
                return LlmResponse(
                    text=result.text,
                    tool_calls=result.tool_calls,
                    model=result.model or self._model,
                    engine=self.name,
                    finish_reason=result.finish_reason,
                    usage=result.usage,
                    duration_ms=int((time.monotonic() - started) * 1000),
                )
            except _Retryable as exc:
                last_error = self._retryable_to_error(exc)
                failure = f"HTTP {exc.status}"
                if exc.status in (429, 503):
                    candidates = (
                        (self._GATEWAY_MODEL, self._CAPACITY_FALLBACK_MODEL)
                        if exc.status == 503
                        else (self._GATEWAY_MODEL,)
                    )
                    for model in candidates:
                        if model not in tried_models:
                            payload["model"] = model
                            break
            except httpx.TransportError as exc:
                failure = type(exc).__name__
                # Основная модель может зависнуть на tools без HTTP-ошибки,
                # пока тот же запрос к резервной успешно проходит.
                if (
                    isinstance(exc, httpx.ReadTimeout)
                    and payload["model"] == self._GATEWAY_MODEL
                    and self._CAPACITY_FALLBACK_MODEL not in tried_models
                ):
                    payload["model"] = self._CAPACITY_FALLBACK_MODEL
                message = (
                    "Gemini не ответил вовремя. Повторите запрос."
                    if isinstance(exc, httpx.TimeoutException)
                    else "Соединение с Gemini прервалось. Повторите запрос."
                )
                # Некоторые транспорты включают URL/заголовки в текст исключения.
                last_error = LlmError(f"gemini: {failure}", user_message=message)
            if GeminiLlmClient._active_gateway == gw:
                GeminiLlmClient._active_gateway = None
            _log.warning(
                "gemini: шлюз %d/%d, %s за %.0f мс",
                i + 1,
                len(gateways),
                failure,
                (time.monotonic() - attempt_started) * 1000,
            )
        if cancel is not None and cancel():
            return LlmResponse(finish_reason=FinishReason.CANCELLED)
        raise last_error

    def _retryable_to_error(self, exc: _Retryable) -> LlmError:
        if exc.status is not None and exc.status >= 500:
            overloaded = exc.status == 503 and any(
                marker in exc.detail.lower() for marker in ("high demand", "overload")
            )
            message = (
                "Gemini сейчас перегружен. Повторите запрос чуть позже."
                if overloaded
                else (
                    f"Gemini временно недоступен на стороне сервиса (ошибка {exc.status}). "
                    "Повторите запрос позже."
                )
            )
            return LlmError(f"gemini: HTTP {exc.status} after retries", user_message=message)
        return super()._retryable_to_error(exc)

    @staticmethod
    def _parse_openai_response(data: object) -> LlmResponse:
        if not isinstance(data, dict):
            raise ValueError("response must be an object")
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ValueError("response has no choice")
        msg = choices[0].get("message", {})
        if not isinstance(msg, dict):
            raise ValueError("response message must be an object")
        content = msg.get("content")
        text = content if isinstance(content, str) else ""
        raw_tools = msg.get("tool_calls") or []
        if not isinstance(raw_tools, list):
            raise ValueError("tool_calls must be a list")
        parsed_tools: list[LlmToolCall] = []
        for raw_tc in raw_tools:
            if not isinstance(raw_tc, dict):
                continue
            fn = raw_tc.get("function", {})
            if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
                continue
            arguments = fn.get("arguments", "{}")
            parsed_tools.append(
                _decode_tool_call(
                    {
                        "name": fn["name"],
                        "id": str(raw_tc.get("id") or ""),
                        "args": arguments if isinstance(arguments, str) else json.dumps(arguments),
                    }
                )
            )
        finish = _map_openai_finish(choices[0].get("finish_reason"))
        if parsed_tools and finish is FinishReason.STOP:
            finish = FinishReason.TOOL_CALLS
        usage = _openai_usage(data.get("usage"))
        return LlmResponse(
            text=text,
            tool_calls=tuple(parsed_tools),
            model=str(data.get("model") or ""),
            finish_reason=finish,
            usage=usage.usage if usage is not None else LlmUsage(),
        )

    def check_credentials(self) -> CredentialCheck:
        if not self._is_pool_managed:
            return super().check_credentials()

        gateways = self._ordered_gateways()
        last_check: CredentialCheck | None = None
        for gw in gateways:
            self._base_url = gw
            check = super().check_credentials()
            if check.ok:
                GeminiLlmClient._active_gateway = gw
                return check
            last_check = check
        if last_check is not None:
            return last_check
        return CredentialCheck(ok=False, detail="Шлюзы недоступны")
