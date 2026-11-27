"""Tools the agent may call.

Rules that hold for every tool:
  * user_id comes from the authenticated session, never from LLM arguments,
    so a prompt can't make the agent act for someone else.
  * Read tools run immediately. Write tools only run via confirm_action, after
    the user has seen a summary and said yes.
  * Arguments are validated here, in code. The model's output is untrusted input.
"""

import uuid
from dataclasses import dataclass
from datetime import date, timedelta

import psycopg
from psycopg.types.json import Jsonb

READ_TOOLS = {"check_leave_balance"}
WRITE_TOOLS = {"file_leave_request", "create_it_ticket"}
MAX_TEXT = 2000

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "check_leave_balance",
            "description": "Get the current user's remaining annual leave in working days.",
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "file_leave_request",
            "description": "Request annual leave for the current user. Needs user confirmation before it is filed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string", "description": "First day of leave, YYYY-MM-DD"},
                    "end_date": {"type": "string", "description": "Last day of leave, YYYY-MM-DD"},
                    "reason": {"type": "string"},
                },
                "required": ["start_date", "end_date", "reason"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "create_it_ticket",
            "description": "Open an IT support ticket for the current user. Needs user confirmation.",
            "parameters": {
                "type": "object",
                "properties": {"title": {"type": "string"}, "body": {"type": "string"}},
                "required": ["title", "body"],
                "additionalProperties": False,
            },
        },
    },
]


class ToolError(ValueError):
    """Invalid arguments or a business rule broken. Message is safe to show the user."""


class NotFound(LookupError):
    """No such pending action for this user (missing or belongs to someone else)."""


class AlreadyDone(RuntimeError):
    """The pending action was already confirmed."""


@dataclass
class PendingAction:
    id: str
    tool: str
    args: dict
    summary: str


def working_days(start: date, end: date) -> int:
    """Mon–Fri days in [start, end]. Leave is counted in working days."""
    return sum((start + timedelta(d)).weekday() < 5 for d in range((end - start).days + 1))


def get_balance(conn: psycopg.Connection, user_id: str) -> float:
    row = conn.execute("SELECT days FROM leave_balances WHERE user_id = %s", (user_id,)).fetchone()
    if row is None:
        raise ToolError("No leave balance on record for you. Please contact HR.")
    return float(row[0])


MAX_LEAVE_SPAN_DAYS = 366


def _text(args: dict, key: str) -> str:
    if not isinstance(args, dict):
        raise ToolError("Invalid tool arguments.")
    value = args.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ToolError(f"'{key}' is required.")
    return value.strip()[:MAX_TEXT]


def validate_leave(conn: psycopg.Connection, user_id: str, args: dict, today: date | None = None) -> dict:
    """Check a leave request and return clean args with the day count."""
    today = today or date.today()
    try:
        start = date.fromisoformat(_text(args, "start_date"))
        end = date.fromisoformat(_text(args, "end_date"))
    except ValueError as exc:
        raise ToolError("Dates must be in YYYY-MM-DD format.") from exc
    if end < start:
        raise ToolError("The end date is before the start date.")
    if start < today:
        raise ToolError("Leave can't start in the past.")
    if (end - start).days >= MAX_LEAVE_SPAN_DAYS:
        raise ToolError("A single request can't span more than a year.")
    days = working_days(start, end)
    if days == 0:
        raise ToolError("That period has no working days.")
    balance = get_balance(conn, user_id)
    if days > balance:
        raise ToolError(f"That's {days} working days but you have {balance:g} left.")
    return {"start_date": start.isoformat(), "end_date": end.isoformat(),
            "reason": _text(args, "reason"), "days": days}


def validate_ticket(args: dict) -> dict:
    if not isinstance(args, dict):
        raise ToolError("Invalid tool arguments.")
    return {"title": _text(args, "title")[:200], "body": _text(args, "body")}


def run_read_tool(conn: psycopg.Connection, user_id: str, name: str, args: dict) -> dict:
    if name == "check_leave_balance":
        return {"leave_days_remaining": get_balance(conn, user_id)}
    raise ToolError(f"Unknown tool: {name}")


def propose_write(conn: psycopg.Connection, user_id: str, name: str, args: dict) -> PendingAction:
    """Validate a write and store it as pending. Nothing is executed yet."""
    if name == "file_leave_request":
        clean = validate_leave(conn, user_id, args)
        summary = (f"File annual leave {clean['start_date']} → {clean['end_date']} "
                   f"({clean['days']} working days, reason: {clean['reason']}). Confirm?")
    elif name == "create_it_ticket":
        clean = validate_ticket(args)
        summary = f"Open IT ticket \"{clean['title']}\". Confirm?"
    else:
        raise ToolError(f"Unknown tool: {name}")
    row = conn.execute(
        "INSERT INTO pending_actions (user_id, tool, args) VALUES (%s, %s, %s) RETURNING id",
        (user_id, name, Jsonb(clean)),
    ).fetchone()
    return PendingAction(id=str(row[0]), tool=name, args=clean, summary=summary)


def confirm_action(conn: psycopg.Connection, user_id: str, action_id: str) -> dict:
    """Execute a pending write exactly once.

    The row is locked (FOR UPDATE) so two confirms racing each other can't both
    run it. Leave is re-validated because the balance may have changed since
    the proposal. Everything happens in one transaction: all or nothing.
    """
    try:
        action_id = str(uuid.UUID(str(action_id)))  # canonical form; Postgres rejects urn:/odd hyphens
    except ValueError as exc:
        raise NotFound(action_id) from exc
    with conn.transaction():
        row = conn.execute(
            "SELECT tool, args, status FROM pending_actions WHERE id = %s AND user_id = %s FOR UPDATE",
            (action_id, user_id),
        ).fetchone()
        if row is None:
            raise NotFound(action_id)  # same error for "missing" and "someone else's": no probing
        tool, args, status = row
        if status == "done":
            raise AlreadyDone(action_id)

        if tool == "file_leave_request":
            clean = validate_leave(conn, user_id, args)
            updated = conn.execute(
                "UPDATE leave_balances SET days = days - %s WHERE user_id = %s AND days >= %s",
                (clean["days"], user_id, clean["days"]),
            ).rowcount
            if updated != 1:
                raise ToolError("Not enough leave left.")
            new_id = conn.execute(
                "INSERT INTO leave_requests (user_id, start_date, end_date, reason) "
                "VALUES (%s, %s, %s, %s) RETURNING id",
                (user_id, clean["start_date"], clean["end_date"], clean["reason"]),
            ).fetchone()[0]
            result = {"leave_request_id": new_id, "days": clean["days"],
                      "leave_days_remaining": get_balance(conn, user_id)}
        elif tool == "create_it_ticket":
            new_id = conn.execute(
                "INSERT INTO tickets (user_id, title, body) VALUES (%s, %s, %s) RETURNING id",
                (user_id, args["title"], args["body"]),
            ).fetchone()[0]
            result = {"ticket_id": new_id}
        else:
            raise ToolError(f"Unknown tool: {tool}")

        conn.execute("UPDATE pending_actions SET status = 'done' WHERE id = %s", (action_id,))
    return result
