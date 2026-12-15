"""Tests for the email-triage workflow: pure helper functions plus an end-to-end run
with the external activities stubbed out."""

import asyncio
import json
from datetime import timedelta
from typing import Any

import mistralai.workflows as workflows
from mistralai.workflows.testing import create_test_worker

from worker.workflows import email_triage as et

WORKFLOW_EXECUTION_TIMEOUT = timedelta(seconds=10)


def test_tool_payload_parses_mcp_text() -> None:
    result = {"content": [{"type": "text", "text": json.dumps({"labels": []})}]}
    assert et._tool_payload(result) == {"labels": []}


def test_tool_payload_passes_non_mcp_result_through() -> None:
    assert et._tool_payload({"already": 1}) == {"already": 1}


def test_item_from_gmail_thread_uses_last_message() -> None:
    thread = {
        "id": "t1",
        "messages": [
            {
                "id": "m1",
                "sender": "a@x.de",
                "subject": "s",
                "date": "d",
                "plaintextBody": "hello",
                "snippet": "sn",
            }
        ],
    }
    item = et._item_from_gmail_thread(thread)
    assert item.source == "gmail"
    assert item.thread_id == "t1"
    assert item.message_id == "m1"
    assert item.body == "hello"


def test_item_from_gmail_thread_truncates_long_body() -> None:
    thread = {"id": "t", "messages": [{"id": "m", "plaintextBody": "x" * 10000}]}
    assert len(et._item_from_gmail_thread(thread).body) == et.MAX_BODY_CHARS


def test_item_from_strato_message_parses_plain_mail() -> None:
    raw = (
        b"From: s@example.de\r\nSubject: Hi\r\n"
        b"Date: Mon, 15 Dec 2026 10:00:00 +0000\r\n"
        b"Content-Type: text/plain\r\n\r\nBody text"
    )
    item = et._item_from_strato_message(raw, 0)
    assert item.source == "strato"
    assert item.sender == "s@example.de"
    assert item.subject == "Hi"
    assert item.date.startswith("2026-12-15")
    assert "Body text" in item.body


def test_build_classify_request_mentions_labels_and_items() -> None:
    items = [
        et.EmailItem(source="gmail", thread_id="t", sender="a", subject="s", body="b")
    ]
    request = et._build_classify_request(items, et.TRIAGE_LABELS)
    first = request.messages[0]
    system_text = first["content"] if isinstance(first, dict) else first.content
    assert "Triage" in system_text
    for name in et.TRIAGE_LABELS:
        assert name in system_text
    user = request.messages[-1].content
    assert '"subject": "s"' in user


def test_digest_body_orders_high_priority_first() -> None:
    items = [
        et.EmailItem(source="gmail", sender="a", subject="low one"),
        et.EmailItem(source="strato", sender="b", subject="high one"),
    ]
    verdicts = [
        et.TriageVerdict(
            index=0, label="Newsletter", priority="low", star=False, summary="x"
        ),
        et.TriageVerdict(
            index=1, label="Wichtig", priority="high", star=True, summary="y"
        ),
    ]
    body = et._digest_body(items, verdicts)
    assert body.index("HIGH") < body.index("LOW")
    assert "*" in body
    assert "Strato" in body


@workflows.activity(name="list-gmail-labels")
async def _stub_labels() -> list[dict[str, Any]]:
    return [{"name": name, "labelId": f"L-{name}"} for name in et.TRIAGE_LABELS]


@workflows.activity(name="ensure-triage-labels")
async def _stub_ensure(label_names: list[str]) -> dict[str, str]:
    return {name: f"L-{name}" for name in label_names}


@workflows.activity(name="fetch-gmail-unread")
async def _stub_gmail(max_items: int) -> list[et.EmailItem]:
    return [
        et.EmailItem(
            source="gmail",
            thread_id="t1",
            message_id="m1",
            sender="rechnung@firma.de",
            subject="Rechnung",
            body="Bitte zahlen",
        )
    ]


@workflows.activity(name="fetch-strato-unread")
async def _stub_strato(max_items: int) -> list[et.EmailItem]:
    return []


@workflows.activity(name="classify-emails")
async def _stub_classify(
    items: list[et.EmailItem], label_names: list[str]
) -> et.TriageVerdicts:
    return et.TriageVerdicts(
        items=[
            et.TriageVerdict(
                index=i, label="Wichtig", priority="high", star=True, summary=f"s{i}"
            )
            for i in range(len(items))
        ]
    )


@workflows.activity(name="apply-gmail-verdicts")
async def _stub_apply(
    items: list[et.EmailItem],
    verdicts: list[et.TriageVerdict],
    label_map: dict[str, str],
    dry_run: bool,
) -> list[et.AppliedAction]:
    return [
        et.AppliedAction(thread_id="t1", label="Wichtig", star=True, dry_run=dry_run)
    ]


@workflows.activity(name="send-digest")
async def _stub_digest(to: str, body: str, dry_run: bool) -> bool:
    return not dry_run


STUB_ACTIVITIES = [
    _stub_labels,
    _stub_ensure,
    _stub_gmail,
    _stub_strato,
    _stub_classify,
    _stub_apply,
    _stub_digest,
]


async def test_workflow_triage_dry_run(temporal_env: Any) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[et.EmailTriageWorkflow],
        activities=STUB_ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "email-triage",
            {"mode": "triage", "max_items": 5, "dry_run": True},
            id="test-email-triage-dry",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
        assert result["processed"] == 1
        assert result["actions"][0]["label"] == "Wichtig"
        assert result["actions"][0]["dry_run"] is True
        assert result["digest_sent"] is False


async def test_workflow_digest_mode_sends(temporal_env: Any) -> None:
    async with create_test_worker(
        temporal_env,
        workflows=[et.EmailTriageWorkflow],
        activities=STUB_ACTIVITIES,
    ):
        handle = await temporal_env.client.start_workflow(
            "email-triage",
            {
                "mode": "digest",
                "max_items": 5,
                "dry_run": False,
                "digest_to": "me@example.de",
            },
            id="test-email-triage-digest",
            task_queue="test-task-queue",
            execution_timeout=WORKFLOW_EXECUTION_TIMEOUT,
        )
        result = await asyncio.wait_for(handle.result(), timeout=15)
        assert result["mode"] == "digest"
        assert result["digest_sent"] is True
        assert "Rechnung" in result["digest_preview"]
