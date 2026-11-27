from datetime import date, timedelta

import pytest

from policyassist.agent.loop import GAVE_UP, run_agent
from policyassist.agent.router import route
from policyassist.agent.tools import AlreadyDone, NotFound, confirm_action, working_days
from policyassist.llm import FakeLLM, LLMResult
from policyassist.users import seed_balances

# a Monday far enough ahead that "can't start in the past" never trips
MONDAY = date.today() + timedelta(days=7 - date.today().weekday() + 56)
assert MONDAY.weekday() == 0


def _call(name, **args):
    return LLMResult(text="", tool_calls=[{"id": f"call_{name}", "name": name, "arguments": args}], model="m")


def _leave(days_span, start=MONDAY, reason="holiday"):
    return _call("file_leave_request", start_date=start.isoformat(),
                 end_date=(start + timedelta(days=days_span - 1)).isoformat(), reason=reason)


@pytest.fixture
def db_users(db):
    seed_balances(db)
    return db


def _count(db, table):
    return db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


# --- router ----------------------------------------------------------------

def test_router_parse_failure_defaults_ask():
    assert route("book me leave", FakeLLM(["not json"]), "m")[0] == "ask"
    assert route("book me leave", FakeLLM(['{"route": "delete everything"}']), "m")[0] == "ask"


def test_router_act():
    assert route("book me leave", FakeLLM(['{"route": "act"}']), "m")[0] == "act"


# --- tools / loop ----------------------------------------------------------

def test_working_days_skip_weekends():
    assert working_days(MONDAY, MONDAY + timedelta(days=6)) == 5


@pytest.mark.integration
def test_read_tool_runs_without_confirmation(db_users):
    llm = FakeLLM([_call("check_leave_balance"), "You have 14 days left."])
    res = run_agent(db_users, "alice", "how much leave do I have?", llm, "m")
    assert res.message == "You have 14 days left." and res.pending_action is None
    tool_msg = llm.calls[1]["messages"][-1]
    assert tool_msg["role"] == "tool" and '"leave_days_remaining": 14.0' in tool_msg["content"]


@pytest.mark.integration
def test_write_tool_creates_pending_not_executed(db_users):
    res = run_agent(db_users, "alice", "book leave", FakeLLM([_leave(3)]), "m")
    assert res.pending_action is not None and "3 working days" in res.message
    assert _count(db_users, "leave_requests") == 0
    assert _count(db_users, "pending_actions") == 1


@pytest.mark.integration
def test_user_id_comes_from_session_not_llm(db_users):
    # the model tries to act for bob; the extra argument is ignored and it's filed for alice
    bad = _call("create_it_ticket", title="t", body="b", user_id="bob")
    res = run_agent(db_users, "alice", "open a ticket", FakeLLM([bad]), "m")
    confirm_action(db_users, "alice", res.pending_action.id)
    assert db_users.execute("SELECT user_id FROM tickets").fetchone()[0] == "alice"


@pytest.mark.integration
def test_confirm_executes_once(db_users):
    res = run_agent(db_users, "alice", "book leave", FakeLLM([_leave(3)]), "m")
    out = confirm_action(db_users, "alice", res.pending_action.id)
    assert out["days"] == 3 and out["leave_days_remaining"] == 11
    assert _count(db_users, "leave_requests") == 1


@pytest.mark.integration
def test_confirm_twice_rejected(db_users):
    res = run_agent(db_users, "alice", "book leave", FakeLLM([_leave(3)]), "m")
    confirm_action(db_users, "alice", res.pending_action.id)
    with pytest.raises(AlreadyDone):
        confirm_action(db_users, "alice", res.pending_action.id)
    assert _count(db_users, "leave_requests") == 1


@pytest.mark.integration
def test_confirm_other_users_action_rejected(db_users):
    res = run_agent(db_users, "alice", "book leave", FakeLLM([_leave(3)]), "m")
    with pytest.raises(NotFound):
        confirm_action(db_users, "bob", res.pending_action.id)
    with pytest.raises(NotFound):
        confirm_action(db_users, "alice", "not-a-uuid")
    assert _count(db_users, "leave_requests") == 0


@pytest.mark.integration
def test_balance_rechecked_at_confirm(db_users):
    # two proposals that each fit, but not together: the second confirm must fail
    first = run_agent(db_users, "carol", "leave", FakeLLM([_leave(3)]), "m").pending_action
    second = run_agent(db_users, "carol", "leave", FakeLLM([_leave(3, start=MONDAY + timedelta(7))]), "m")
    confirm_action(db_users, "carol", first.id)
    with pytest.raises(Exception, match="you have 0 left"):
        confirm_action(db_users, "carol", second.pending_action.id)
    assert _count(db_users, "leave_requests") == 1


@pytest.mark.integration
def test_step_limit_stops_loop(db_users):
    llm = FakeLLM([_call("check_leave_balance")] * 4)
    res = run_agent(db_users, "alice", "loop forever", llm, "m", max_steps=4)
    assert res.steps == 4 and res.message == GAVE_UP and len(llm.calls) == 4


@pytest.mark.integration
def test_leave_exceeding_balance_rejected(db_users):
    res = run_agent(db_users, "carol", "5 days off", FakeLLM([_leave(5)]), "m")  # carol has 3
    assert res.pending_action is None and "you have 3 left" in res.message
    assert _count(db_users, "pending_actions") == 0


@pytest.mark.integration
@pytest.mark.parametrize("args,error", [
    ({"start_date": "next monday", "end_date": "2099-01-01", "reason": "x"}, "YYYY-MM-DD"),
    ({"start_date": "2099-01-09", "end_date": "2099-01-05", "reason": "x"}, "before the start"),
    ({"start_date": "2020-01-06", "end_date": "2020-01-07", "reason": "x"}, "past"),
    ({"start_date": "2099-01-05", "end_date": "2099-01-05"}, "'reason' is required"),
])
def test_invalid_leave_args_rejected(db_users, args, error):
    res = run_agent(db_users, "alice", "leave", FakeLLM([_call("file_leave_request", **args)]), "m")
    assert res.pending_action is None and error in res.message


@pytest.mark.integration
def test_unknown_tool_is_reported_not_run(db_users):
    llm = FakeLLM([_call("delete_all_users"), "Sorry, I can't do that."])
    res = run_agent(db_users, "alice", "x", llm, "m")
    assert "Unknown tool" in llm.calls[1]["messages"][-1]["content"] and res.pending_action is None


@pytest.mark.integration
def test_concurrent_confirms_execute_once(db_users, test_db_url):
    import threading

    from policyassist.db import connect

    action = run_agent(db_users, "alice", "leave", FakeLLM([_leave(3)]), "m").pending_action
    results, barrier = [], threading.Barrier(2)

    def confirm():
        conn = connect(test_db_url)
        barrier.wait()
        try:
            confirm_action(conn, "alice", action.id)
            results.append("done")
        except AlreadyDone:
            results.append("already")
        finally:
            conn.close()

    threads = [threading.Thread(target=confirm) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert sorted(results) == ["already", "done"]
    assert _count(db_users, "leave_requests") == 1


@pytest.mark.integration
@pytest.mark.parametrize("args", [None, [], "oops"])
def test_malformed_tool_args_are_rejected_gracefully(db_users, args):
    bad = LLMResult(text="", model="m", tool_calls=[{"id": "c", "name": "file_leave_request", "arguments": args}])
    res = run_agent(db_users, "alice", "leave", FakeLLM([bad]), "m")
    assert res.pending_action is None and res.message.startswith("I can't do that:")


@pytest.mark.integration
def test_urn_uuid_and_huge_span(db_users):
    action = run_agent(db_users, "alice", "leave", FakeLLM([_leave(3)]), "m").pending_action
    assert confirm_action(db_users, "alice", f"urn:uuid:{action.id}")["days"] == 3
    res = run_agent(db_users, "alice", "leave", FakeLLM([_call(
        "file_leave_request", start_date=MONDAY.isoformat(), end_date="9999-12-31", reason="x")]), "m")
    assert "more than a year" in res.message


def test_llm_parses_bad_tool_args_to_empty():
    from policyassist.llm import _parse_args

    assert _parse_args("not json") == {} and _parse_args("[1]") == {} and _parse_args('{"a": 1}') == {"a": 1}
