from __future__ import annotations

import json
import re
import threading
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anthropic
import httpx2

from taxonomy.schema import load_taxonomy

_OIL_CODE = next(
    c.source_code
    for c in load_taxonomy("profiles/example/taxonomy/v1.yaml").categories
    if c.id == "aceites_y_grasas"
)
_ITEM = re.compile(r"^(\d+)\. (.*)$", re.MULTILINE)


class FakeConverse:
    def __init__(
        self,
        *,
        wrong_count_on: int | None = None,
        refuse_on: str | None = None,
        usage: dict[str, int] | None = None,
        error: Exception | None = None,
        error_after: int | None = None,
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._error_after = error_after
        self._wrong_count_on = wrong_count_on
        self._refuse_on = refuse_on
        self._usage = usage or {
            "inputTokens": 100,
            "outputTokens": 50,
            "cacheReadInputTokens": 1000,
            "cacheWriteInputTokens": 0,
        }
        self._error = error

    def converse(self, **request):
        with self._lock:
            self.calls.append(request)
            count = len(self.calls)
        if self._error is not None and (self._error_after is None or count > self._error_after):
            raise self._error
        user = request["messages"][0]["content"][0]["text"]
        items = _ITEM.findall(user)
        if self._refuse_on is not None and self._refuse_on in user:
            return {
                "output": {"message": {"content": []}},
                "usage": self._usage,
                "stopReason": "refusal",
            }
        if self._wrong_count_on == len(items):
            items = items[:-1]
        answers = [
            {"item": int(n), "code": 0 if "descuento" in text else _OIL_CODE} for n, text in items
        ]
        text = json.dumps({"answers": answers})
        return {
            "output": {"message": {"content": [{"reasoningContent": {}}, {"text": text}]}},
            "usage": self._usage,
            "stopReason": "end_turn",
        }


class FakeS3:
    def __init__(self, fail_download_after: int | None = None):
        self.objects: dict[tuple[str, str], bytes] = {}
        self._downloads = 0
        self._fail_after = fail_download_after

    def upload_file(self, filename, bucket, key):
        self.objects[(bucket, key)] = Path(filename).read_bytes()

    def put(self, bucket, key, data: bytes):
        self.objects[(bucket, key)] = data

    def get_paginator(self, name):
        assert name == "list_objects_v2"
        store = self

        class _Paginator:
            def paginate(self, Bucket, Prefix):
                keys = sorted(k for b, k in store.objects if b == Bucket and k.startswith(Prefix))
                yield {"Contents": [{"Key": k} for k in keys]} if keys else {}

        return _Paginator()

    def download_file(self, bucket, key, filename):
        self._downloads += 1
        data = self.objects[(bucket, key)]
        if self._fail_after is not None and self._downloads > self._fail_after:
            Path(filename).write_bytes(data[: len(data) // 2])
            raise OSError("connection reset")
        Path(filename).write_bytes(data)


class FakeBedrock:
    def __init__(self, statuses: dict[str, str] | None = None):
        self.created: list[dict] = []
        self.statuses = statuses or {}

    def create_model_invocation_job(self, **kwargs):
        self.created.append(kwargs)
        return {
            "jobArn": f"arn:aws:bedrock:us-east-1:111:model-invocation-job/job{len(self.created)}"
        }

    def get_model_invocation_job(self, jobIdentifier):
        return {"status": self.statuses.get(jobIdentifier, "InProgress")}


class FakeFoundry:
    def __init__(
        self,
        *,
        rejects: str | None = None,
        refuse_on: str | None = None,
        errors: Sequence[Exception] = (),
    ) -> None:
        self.calls: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._rejects = rejects
        self._refuse_on = refuse_on
        self.errors = list(errors)
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **request: Any) -> SimpleNamespace:
        with self._lock:
            self.calls.append(request)
            error = self.errors.pop(0) if self.errors else None
        if error is not None:
            raise error
        user = request["messages"][0]["content"]
        if self._rejects is not None and self._rejects in user:
            raise foundry_status(anthropic.BadRequestError, 400)
        stop_reason = "end_turn"
        answers = [
            {"item": int(n), "code": 0 if "descuento" in item else _OIL_CODE}
            for n, item in _ITEM.findall(user)
        ]
        text = json.dumps({"answers": answers})
        if self._refuse_on is not None and self._refuse_on in user:
            stop_reason, text = "refusal", ""
        return SimpleNamespace(
            content=[
                SimpleNamespace(type="thinking", thinking="..."),
                SimpleNamespace(type="text", text=text),
            ],
            stop_reason=stop_reason,
            usage=SimpleNamespace(
                input_tokens=100,
                output_tokens=50,
                cache_read_input_tokens=1000,
                cache_creation_input_tokens=0,
            ),
        )


def foundry_status(error_class: type[anthropic.APIStatusError], status: int) -> Exception:
    request = httpx2.Request("POST", "https://example-resource.example/anthropic/v1/messages")
    return error_class(
        f"status {status}", response=httpx2.Response(status, request=request), body=None
    )
