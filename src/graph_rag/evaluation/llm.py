"""Последовательный клиент учебного шлюза: лимиты, повторы и фактический usage"""

from __future__ import annotations

import math
import re
import time
from collections import deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path

import openai
from openai.types.chat import ChatCompletion
from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

WINDOW_S = 60.0
MAX_RETRY_AFTER_S = 300.0
THINK_BLOCK = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)


class LLMSettings(BaseSettings):
    """Настройки из окружения или явно переданного .env; ключ не попадает в repr"""

    model_config = SettingsConfigDict(env_prefix="LLM_", extra="ignore", env_file_encoding="utf-8")

    api_key: SecretStr = SecretStr("")
    base_url: str = "https://ftii.llm.actcognitive.org/v1"
    model: str = "bonsai2-27b"
    rpm_limit: int = Field(default=20, ge=1)
    tpm_limit: int = Field(default=100_000, ge=1)
    max_in_flight: int = Field(default=2, ge=1)
    safety_fraction: float = Field(default=0.8, gt=0, le=1)
    timeout_s: float = Field(default=60.0, gt=0)
    max_attempts: int = Field(default=4, ge=1)
    backoff_s: float = Field(default=2.0, ge=0)
    max_backoff_s: float = Field(default=60.0, ge=0)

    @property
    def safe_rpm(self) -> int:
        return max(1, math.floor(self.rpm_limit * self.safety_fraction))

    @property
    def safe_tpm(self) -> int:
        return max(1, math.floor(self.tpm_limit * self.safety_fraction))


def load_settings(env_file: Path | None = None) -> LLMSettings:
    if env_file is not None and not env_file.is_file():
        raise ValueError(f"Env file not found: {env_file}")
    return LLMSettings(_env_file=env_file)


@dataclass(frozen=True, slots=True)
class Usage:
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass(frozen=True, slots=True)
class Attempt:
    status: str
    http_status: int | None
    latency_ms: float
    usage: Usage | None
    retry_after_s: float | None = None
    error: str | None = None


@dataclass(frozen=True, slots=True)
class Completion:
    text: str | None
    finish_reason: str | None
    reasoning_detected: bool
    attempts: list[Attempt]
    waited_s: float
    error: str | None

    @property
    def usage(self) -> Usage:
        """Сумма только сообщённого API usage; неизвестные попытки не оцениваются"""
        known = [a.usage for a in self.attempts if a.usage is not None]
        return Usage(
            sum(u.prompt_tokens for u in known),
            sum(u.completion_tokens for u in known),
            sum(u.total_tokens for u in known),
        )

    @property
    def usage_unknown_calls(self) -> int:
        return sum(1 for attempt in self.attempts if attempt.usage is None)

    @property
    def latency_ms(self) -> float:
        return sum(attempt.latency_ms for attempt in self.attempts)


@dataclass(slots=True)
class _Event:
    started_s: float
    tokens: float


class RateLimiter:
    """Скользящее окно 60 с по запросам и токенам для одного последовательного процесса"""

    def __init__(
        self,
        *,
        requests_per_minute: int,
        tokens_per_minute: int,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if requests_per_minute < 1 or tokens_per_minute < 1:
            raise ValueError("Rate limits must be positive")
        self.requests_per_minute = requests_per_minute
        self.tokens_per_minute = tokens_per_minute
        self._clock = clock
        self._sleep = sleep
        self._events: deque[_Event] = deque()

    def acquire(self, estimated_tokens: int) -> float:
        """Дождаться места в окне и занять его оценкой; вернуть время ожидания"""
        waited = 0.0
        while True:
            now = self._clock()
            while self._events and now - self._events[0].started_s >= WINDOW_S:
                self._events.popleft()
            used = sum(event.tokens for event in self._events)
            fits = (
                len(self._events) < self.requests_per_minute
                and used + estimated_tokens <= self.tokens_per_minute
            )
            if not self._events or fits:
                self._events.append(_Event(now, float(estimated_tokens)))
                return waited
            delay = max(0.01, WINDOW_S - (now - self._events[0].started_s))
            self._sleep(delay)
            waited += delay

    def settle(self, actual_tokens: int) -> None:
        """Заменить оценку последнего запроса фактическим usage"""
        if self._events:
            self._events[-1].tokens = float(actual_tokens)


def parse_retry_after(value: str | None, *, now: datetime | None = None) -> float | None:
    if value is None or not value.strip():
        return None
    try:
        seconds = float(value)
    except ValueError:
        try:
            moment = parsedate_to_datetime(value)
        except (TypeError, ValueError):
            return None
        seconds = (moment - (now or datetime.now(UTC))).total_seconds()
    if not math.isfinite(seconds):
        return None
    return min(max(0.0, seconds), MAX_RETRY_AFTER_S)


def strip_reasoning(text: str) -> tuple[str, bool]:
    cleaned = THINK_BLOCK.sub("", text)
    return cleaned.strip(), cleaned != text


CreateCompletion = Callable[..., ChatCompletion]


class LLMClient:
    """Простой последовательный клиент: один запрос в полёте, общий лимит, ограниченные повторы"""

    def __init__(
        self,
        settings: LLMSettings,
        create: CreateCompletion,
        *,
        limiter: RateLimiter | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self.settings = settings
        self._create = create
        self._sleep = sleep
        self._clock = clock
        self.limiter = limiter or RateLimiter(
            requests_per_minute=settings.safe_rpm,
            tokens_per_minute=settings.safe_tpm,
            sleep=sleep,
        )
        self._secret = settings.api_key.get_secret_value()

    @classmethod
    def from_settings(cls, settings: LLMSettings) -> LLMClient:
        key = settings.api_key.get_secret_value().strip()
        if not key:
            raise ValueError("LLM_API_KEY is not set: export it or pass --env-file")
        client = openai.OpenAI(
            api_key=key,
            base_url=settings.base_url,
            timeout=settings.timeout_s,
            max_retries=0,
        )
        return cls(settings, client.chat.completions.create)

    def complete(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        max_tokens: int,
        temperature: float,
        extra_body: Mapping[str, object] | None,
        estimated_tokens: int,
    ) -> Completion:
        attempts: list[Attempt] = []
        waited = 0.0
        for number in range(1, self.settings.max_attempts + 1):
            waited += self.limiter.acquire(estimated_tokens)
            started = self._clock()
            retry_after: float | None = None
            try:
                response = self._create(
                    model=self.settings.model,
                    messages=[dict(message) for message in messages],
                    max_tokens=max_tokens,
                    temperature=temperature,
                    extra_body=dict(extra_body) if extra_body else None,
                )
            except openai.APITimeoutError as exc:
                attempts.append(self._failure("timeout", None, started, exc))
            except openai.APIConnectionError as exc:
                attempts.append(self._failure("connection", None, started, exc))
            except openai.APIStatusError as exc:
                status = exc.status_code
                retry_after = parse_retry_after(exc.response.headers.get("retry-after"))
                retryable = status in (408, 409, 429) or status >= 500
                label = (
                    "rate_limited"
                    if status == 429
                    else "server_error"
                    if status >= 500
                    else "client_error"
                )
                attempts.append(self._failure(label, status, started, exc, retry_after))
                if not retryable:
                    return Completion(None, None, False, attempts, waited, attempts[-1].error)
            else:
                return self._success(response, started, attempts, waited)
            if number < self.settings.max_attempts:
                delay = retry_after if retry_after is not None else self._backoff(number)
                self._sleep(delay)
                waited += delay
        error = f"gave up after {len(attempts)} attempts; last: {attempts[-1].error}"
        return Completion(None, None, False, attempts, waited, error)

    def _backoff(self, number: int) -> float:
        return min(self.settings.max_backoff_s, self.settings.backoff_s * 2 ** (number - 1))

    def _elapsed_ms(self, started: float) -> float:
        return (self._clock() - started) * 1000

    def _redact(self, text: str) -> str:
        return text.replace(self._secret, "***") if self._secret else text

    def _failure(
        self,
        status: str,
        http_status: int | None,
        started: float,
        exc: Exception,
        retry_after: float | None = None,
    ) -> Attempt:
        message = self._redact(f"{type(exc).__name__}: {exc}")[:300]
        return Attempt(status, http_status, self._elapsed_ms(started), None, retry_after, message)

    def _success(
        self,
        response: ChatCompletion,
        started: float,
        attempts: list[Attempt],
        waited: float,
    ) -> Completion:
        latency = self._elapsed_ms(started)
        usage = None
        if response.usage is not None:
            usage = Usage(
                response.usage.prompt_tokens,
                response.usage.completion_tokens,
                response.usage.total_tokens,
            )
            self.limiter.settle(usage.total_tokens)
        if not response.choices or response.choices[0].message.content is None:
            attempts.append(Attempt("invalid_response", 200, latency, usage, None, "empty answer"))
            return Completion(None, None, False, attempts, waited, "empty answer")
        choice = response.choices[0]
        extra = choice.message.model_extra or {}
        text, had_think = strip_reasoning(choice.message.content or "")
        reasoning = had_think or any(extra.get(key) for key in ("reasoning_content", "reasoning"))
        attempts.append(Attempt("ok", 200, latency, usage))
        return Completion(text, choice.finish_reason, reasoning, attempts, waited, None)
