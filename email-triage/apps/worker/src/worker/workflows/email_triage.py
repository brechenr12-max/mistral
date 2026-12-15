"""Email triage workflow: read unread mail from Gmail and a Strato webmail inbox (IMAP),
classify and prioritize it with a Mistral model, label/star Gmail threads, and send a
daily digest email.

Runs as the deployment (no ``on_behalf_of``) so schedules can start it: the Gmail
connector slot uses ``run_as="deployment"`` and resolves a workspace-scope credential,
and the Strato credentials come from workspace secrets bound as environment variables.
The workflow never sends replies, never deletes, never archives: it only adds labels
and stars in Gmail. Strato is read-only (IMAP opened read-only).
"""

import json
import os
from datetime import timedelta
from email import message_from_bytes
from email.message import Message
from email.utils import parsedate_to_datetime
from typing import Any

import pydantic
import mistralai.workflows as workflows
from mistralai.workflows import Depends
from mistralai.workflows.plugins.mistralai import (
    ChatCompletionRequest,
    UserMessage,
    chat_parse_to_model,
)
from mistralai.workflows.plugins.mistralai.connectors import (
    ToolCallClient,
    connector,
    uses_connectors,
)

gmail = connector("gmail", run_as="deployment")

TRIAGE_LABELS = ["Wichtig", "Privat", "Newsletter", "Benachrichtigung", "Erledigt"]
STAR_LABEL_ID = "STARRED"
MAX_BODY_CHARS = 4000

STRATO_IMAP_HOST_DEFAULT = "imap.strato.de"


class EmailItem(pydantic.BaseModel):
    source: str
    thread_id: str | None = None
    message_id: str | None = None
    sender: str = ""
    subject: str = ""
    date: str = ""
    body: str = ""


class TriageVerdict(pydantic.BaseModel):
    index: int
    label: str
    priority: str
    star: bool
    summary: str


class TriageVerdicts(pydantic.BaseModel):
    items: list[TriageVerdict]


class AppliedAction(pydantic.BaseModel):
    thread_id: str
    label: str
    star: bool
    dry_run: bool


class TriageInput(pydantic.BaseModel):
    mode: str = "triage"
    max_items: int = 20
    dry_run: bool = True
    digest_to: str | None = None


class TriageOutput(pydantic.BaseModel):
    mode: str
    processed: int
    actions: list[AppliedAction]
    digest_sent: bool = False
    digest_preview: str | None = None


def _tool_payload(result: Any) -> Any:
    """Unwrap the raw MCP result of a connector ``call_tool`` into parsed JSON."""
    if isinstance(result, dict) and isinstance(result.get("content"), list):
        for part in result["content"]:
            if isinstance(part, dict) and part.get("type") == "text":
                text = part.get("text", "")
                try:
                    return json.loads(text)
                except (json.JSONDecodeError, TypeError):
                    return text
    return result


def _item_from_gmail_thread(thread: dict[str, Any]) -> EmailItem:
    messages = thread.get("messages") or []
    last = messages[-1] if messages else {}
    body = last.get("plaintextBody") or last.get("snippet") or ""
    return EmailItem(
        source="gmail",
        thread_id=thread.get("id"),
        message_id=last.get("id"),
        sender=last.get("sender") or "",
        subject=last.get("subject") or "",
        date=last.get("date") or "",
        body=body[:MAX_BODY_CHARS],
    )


def _item_from_strato_message(raw: bytes, index: int) -> EmailItem:
    msg: Message = message_from_bytes(raw)
    body = ""
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and not part.get_filename():
                payload = part.get_payload(decode=True)
                if payload:
                    body = payload.decode(
                        part.get_content_charset() or "utf-8", errors="replace"
                    )
                    break
    else:
        payload = msg.get_payload(decode=True)
        if payload:
            body = payload.decode(
                msg.get_content_charset() or "utf-8", errors="replace"
            )
    date = ""
    try:
        date = parsedate_to_datetime(msg.get("Date", "")).isoformat()
    except (TypeError, ValueError):
        date = msg.get("Date", "")
    return EmailItem(
        source="strato",
        thread_id=f"strato-{index}",
        sender=msg.get("From", ""),
        subject=msg.get("Subject", ""),
        date=date,
        body=body[:MAX_BODY_CHARS],
    )


def _build_classify_request(
    items: list[EmailItem], label_names: list[str]
) -> ChatCompletionRequest:
    system = (
        "Du bist ein E-Mail-Triage-Assistent. Bewerte jede E-Mail und gib GENAU ein "
        "JSON-Objekt mit dem Feld 'items' zurück: eine Liste mit einem Eintrag pro E-Mail "
        "(Feld 'index' = Position in der Eingabeliste, 0-basiert). Jeder Eintrag hat: "
        "index (int), label (einer von: " + ", ".join(label_names) + "), "
        "priority ('high', 'medium' oder 'low'), star (true nur bei wirklich wichtiger Mail, "
        "z. B. zeitkritisch oder direkt an den Nutzer gerichtet), summary (ein Satz auf Deutsch). "
        "Newsletter, Werbung und automatische Benachrichtigungen sind nie 'high' und nie star."
    )
    payload = [
        {
            "index": i,
            "source": item.source,
            "sender": item.sender,
            "subject": item.subject,
            "date": item.date,
            "body": item.body,
        }
        for i, item in enumerate(items)
    ]
    user = "Bewerte diese E-Mails:\n\n" + json.dumps(payload, ensure_ascii=False)
    return ChatCompletionRequest(
        model="mistral-large-latest",
        messages=[
            {"role": "system", "content": system},
            UserMessage(content=user),
        ],
    )


def _digest_body(items: list[EmailItem], verdicts: list[TriageVerdict]) -> str:
    lines = ["Tägliche E-Mail-Übersicht", ""]
    pairs = sorted(
        zip(items, verdicts, strict=True),
        key=lambda pair: (
            {"high": 0, "medium": 1, "low": 2}.get(pair[1].priority, 3),
            pair[1].index,
        ),
    )
    for item, verdict in pairs:
        star = " *" if verdict.star else ""
        origin = "Gmail" if item.source == "gmail" else "Strato"
        lines.append(
            f"[{verdict.priority.upper()}{star}] ({origin}) {item.sender}: {item.subject}"
        )
        lines.append(f"  {verdict.summary}")
    return "\n".join(lines)


@workflows.activity(
    name="list-gmail-labels", start_to_close_timeout=timedelta(seconds=60)
)
async def list_gmail_labels(
    gmail_client: ToolCallClient = Depends(gmail),
) -> list[dict[str, Any]]:
    result = _tool_payload(
        await gmail_client.call_tool("list_labels", {"pageSize": 100})
    )
    return result.get("labels") or []


@workflows.activity(
    name="ensure-triage-labels", start_to_close_timeout=timedelta(seconds=60)
)
async def ensure_triage_labels(
    label_names: list[str],
    gmail_client: ToolCallClient = Depends(gmail),
) -> dict[str, str]:
    existing = await list_gmail_labels(gmail_client)
    mapping = {
        label["name"]: label["labelId"]
        for label in existing
        if label.get("name") and label.get("labelId")
    }
    for name in label_names:
        if name not in mapping:
            created = _tool_payload(
                await gmail_client.call_tool("create_label", {"displayName": name})
            )
            if created.get("labelId"):
                mapping[name] = created["labelId"]
    return mapping


@workflows.activity(
    name="fetch-gmail-unread", start_to_close_timeout=timedelta(seconds=120)
)
async def fetch_gmail_unread(
    max_items: int,
    gmail_client: ToolCallClient = Depends(gmail),
) -> list[EmailItem]:
    result = _tool_payload(
        await gmail_client.call_tool(
            "search_threads",
            {"query": "in:inbox is:unread", "pageSize": min(max(max_items, 1), 50)},
        )
    )
    threads = result.get("threads") or []
    items: list[EmailItem] = []
    for thread in threads[:max_items]:
        thread_id = thread.get("id")
        if not thread_id:
            continue
        full = _tool_payload(
            await gmail_client.call_tool(
                "get_thread", {"threadId": thread_id, "messageFormat": "FULL_CONTENT"}
            )
        )
        items.append(_item_from_gmail_thread(full))
    return items


@workflows.activity(
    name="fetch-strato-unread", start_to_close_timeout=timedelta(seconds=120)
)
async def fetch_strato_unread(max_items: int) -> list[EmailItem]:
    import imaplib

    host = os.environ.get("STRATO_IMAP_HOST", STRATO_IMAP_HOST_DEFAULT)
    user = os.environ.get("STRATO_IMAP_USER", "")
    password = os.environ.get("STRATO_IMAP_PASSWORD", "")
    if not user or not password:
        return []
    imap = imaplib.IMAP4_SSL(host)
    try:
        imap.login(user, password)
        imap.select("INBOX", readonly=True)
        _typ, data = imap.search(None, "UNSEEN")
        ids = (data[0] or b"").split()[:max_items]
        items: list[EmailItem] = []
        for i, num in enumerate(ids):
            _typ, msg_data = imap.fetch(num, "(RFC822)")
            raw = msg_data[0][1] if msg_data and msg_data[0] else b""
            if raw:
                items.append(_item_from_strato_message(raw, i))
        return items
    finally:
        try:
            imap.logout()
        except Exception:
            pass


@workflows.activity(name="classify-emails", start_to_close_timeout=timedelta(minutes=5))
async def classify_emails(
    items: list[EmailItem], label_names: list[str]
) -> TriageVerdicts:
    request = _build_classify_request(items, label_names)
    return await chat_parse_to_model(TriageVerdicts, request)


@workflows.activity(
    name="apply-gmail-verdicts", start_to_close_timeout=timedelta(seconds=120)
)
async def apply_gmail_verdicts(
    items: list[EmailItem],
    verdicts: list[TriageVerdict],
    label_map: dict[str, str],
    dry_run: bool,
    gmail_client: ToolCallClient = Depends(gmail),
) -> list[AppliedAction]:
    actions: list[AppliedAction] = []
    for item, verdict in zip(items, verdicts, strict=False):
        if item.source != "gmail" or not item.thread_id:
            continue
        label_id = label_map.get(verdict.label)
        if not label_id:
            continue
        label_ids = [label_id] + ([STAR_LABEL_ID] if verdict.star else [])
        if not dry_run:
            await gmail_client.call_tool(
                "label_thread", {"threadId": item.thread_id, "labelIds": label_ids}
            )
        actions.append(
            AppliedAction(
                thread_id=item.thread_id,
                label=verdict.label,
                star=verdict.star,
                dry_run=dry_run,
            )
        )
    return actions


@workflows.activity(name="send-digest", start_to_close_timeout=timedelta(seconds=60))
async def send_digest(
    to: str,
    body: str,
    dry_run: bool,
    gmail_client: ToolCallClient = Depends(gmail),
) -> bool:
    if dry_run:
        return False
    await gmail_client.call_tool(
        "send_email",
        {"to": [to], "subject": "Tägliche E-Mail-Übersicht", "body": body},
    )
    return True


@workflows.workflow.define(name="email-triage")
@uses_connectors(gmail)
class EmailTriageWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, data: TriageInput) -> TriageOutput:
        label_map = await ensure_triage_labels(TRIAGE_LABELS)
        gmail_items = await fetch_gmail_unread(data.max_items)
        strato_items = await fetch_strato_unread(data.max_items)
        items = gmail_items + strato_items
        if not items:
            return TriageOutput(mode=data.mode, processed=0, actions=[])

        verdicts = (await classify_emails(items, TRIAGE_LABELS)).items
        actions = await apply_gmail_verdicts(items, verdicts, label_map, data.dry_run)

        digest_sent = False
        digest_preview = None
        if data.mode == "digest":
            digest_preview = _digest_body(items, verdicts)
            to = data.digest_to or os.environ.get("DIGEST_TO_EMAIL", "")
            if to:
                digest_sent = await send_digest(to, digest_preview, data.dry_run)

        return TriageOutput(
            mode=data.mode,
            processed=len(items),
            actions=actions,
            digest_sent=digest_sent,
            digest_preview=digest_preview,
        )
