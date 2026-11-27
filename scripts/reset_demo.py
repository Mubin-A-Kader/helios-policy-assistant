"""Reset demo state: leave balances back to users.yaml, no requests, tickets or pending actions.

  uv run python -m scripts.reset_demo

Documents, chunks and traces are left alone.
"""

from policyassist.db import connect, init_db
from policyassist.users import seed_balances


def main() -> None:
    conn = connect()
    init_db(conn)
    conn.execute("TRUNCATE leave_requests, tickets, pending_actions, leave_balances, response_cache RESTART IDENTITY")
    seed_balances(conn)
    print("demo state reset: balances restored, requests/tickets/pending/cache cleared")


if __name__ == "__main__":
    main()
