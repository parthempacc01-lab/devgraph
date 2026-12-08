"""Structured JSON logging and per-stage OpenTelemetry tracing for DevGraph."""

from __future__ import annotations

import contextlib
import contextvars
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterator

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode

request_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="")
trace_id_var: contextvars.ContextVar[str] = contextvars.ContextVar("trace_id", default="")

_tracer = trace.get_tracer("devgraph")


class JsonLogFormatter(logging.Formatter):
    """Formats log records as single-line JSON with request/trace correlation IDs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        req_id = request_id_var.get()
        tr_id = trace_id_var.get()
        if req_id:
            payload["request_id"] = req_id
        if tr_id:
            payload["trace_id"] = tr_id
        extra_fields = getattr(record, "extra_fields", None)
        if isinstance(extra_fields, dict):
            payload.update(extra_fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_format: str = "json") -> None:
    """Configure root logger for structured JSON or human-readable text output."""
    root = logging.getLogger()
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    handler = logging.StreamHandler()
    if log_format.lower() == "json":
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s %(levelname)s [%(name)s] %(message)s")
        )
    root.handlers.clear()
    root.addHandler(handler)


@dataclass
class StageSpan:
    name: str
    duration_ms: float
    attributes: dict[str, Any] = field(default_factory=dict)


class StageTraceRecorder:
    """In-process per-request trace collector paired with OpenTelemetry spans."""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex
        self.spans: list[StageSpan] = []

    @contextlib.contextmanager
    def stage(self, name: str, **attributes: Any) -> Iterator[dict[str, Any]]:
        t0 = time.perf_counter()
        attrs: dict[str, Any] = dict(attributes)
        with _tracer.start_as_current_span(f"devgraph.{name}") as otel_span:
            for k, v in attrs.items():
                if isinstance(v, (str, int, float, bool)):
                    otel_span.set_attribute(f"devgraph.{k}", v)
            try:
                yield attrs
            except Exception as exc:
                otel_span.record_exception(exc)
                otel_span.set_status(Status(StatusCode.ERROR, str(exc)))
                raise
            finally:
                dur_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                for k, v in attrs.items():
                    if isinstance(v, (str, int, float, bool)):
                        otel_span.set_attribute(f"devgraph.{k}", v)
                otel_span.set_attribute("devgraph.duration_ms", dur_ms)
                self.spans.append(StageSpan(name=name, duration_ms=dur_ms, attributes=attrs))

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "stages": [
                {
                    "name": s.name,
                    "duration_ms": s.duration_ms,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }
