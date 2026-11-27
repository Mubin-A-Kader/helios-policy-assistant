"""Chat page. Run the API first, then: uv run streamlit run ui/app.py"""

import re

import httpx
import streamlit as st

from client import call, error_text
from policyassist.users import load_users

st.set_page_config(page_title="Helios Policy Assistant", page_icon="📘")
st.title("📘 Helios Policy Assistant")

users = load_users()
user = st.sidebar.selectbox("Signed in as", [u for u in users if users[u].role != "admin"],
                            format_func=lambda u: f"{u} ({', '.join(users[u].groups)})")
st.sidebar.caption("Demo sign-in. Groups decide which policies you can see.")
st.sidebar.markdown("**Try:**\n- How many days can I carry over?\n- What is the L5 salary midpoint?\n"
                    "- How much leave do I have left?\n- Book leave 2027-03-01 to 2027-03-03, family trip")

_MD_SPECIAL = re.compile(r"([\\`*_{}\[\]()<>#+!|~-])")


def md_escape(text: str) -> str:
    """Document titles and headings come from uploaded files: show them, never render them."""
    return _MD_SPECIAL.sub(r"\\\1", text)


history = st.session_state.setdefault("history", {}).setdefault(user, [])


def _done_text(result: dict) -> str:
    if "leave_request_id" in result:
        return (f"✅ Leave request #{result['leave_request_id']} filed ({result['days']} days). "
                f"{result['leave_days_remaining']:g} days left.")
    if "ticket_id" in result:
        return f"✅ IT ticket #{result['ticket_id']} opened."
    return "✅ Done."


def render(i: int, msg: dict) -> None:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])  # Streamlit escapes HTML unless unsafe_allow_html=True; never set it
        if msg.get("citations"):
            with st.expander(f"Sources ({len(msg['citations'])})"):
                for c in msg["citations"]:
                    st.markdown(f"- **{md_escape(c['doc_title'])}** › {md_escape(c['section'])}")
        if msg.get("cached"):
            st.caption("⚡ served from cache")

        pending = msg.get("pending")
        if pending and msg.get("pending_state") == "open":
            yes, no = st.columns(2)
            if yes.button("✅ Confirm", key=f"yes{i}"):
                r = call("POST", f"/confirm/{pending['id']}", user)
                msg["pending_state"] = "done"
                msg["result"] = _done_text(r.json()["result"]) if r.status_code == 200 else f"Failed: {error_text(r)}"
                st.rerun()
            if no.button("✖ Cancel", key=f"no{i}"):
                msg["pending_state"], msg["result"] = "cancelled", "Cancelled. Nothing was filed."
                st.rerun()
        if msg.get("result"):
            st.info(msg["result"])

        if msg["role"] == "assistant" and msg.get("request_id") and not msg.get("rated"):
            up, down, _ = st.columns([1, 1, 8])
            for col, label, rating in ((up, "👍", 1), (down, "👎", -1)):
                if col.button(label, key=f"fb{rating}{i}"):
                    call("POST", "/feedback", user, json={"request_id": msg["request_id"], "rating": rating})
                    msg["rated"] = True
                    st.rerun()


for i, msg in enumerate(history):
    render(i, msg)

if prompt := st.chat_input("Ask about a policy, or ask me to do something"):
    history.append({"role": "user", "content": prompt})
    try:
        with st.spinner("Thinking..."):
            r = call("POST", "/chat", user, json={"message": prompt})
    except httpx.HTTPError as exc:
        history.append({"role": "assistant", "content": f"⚠️ API not reachable ({exc}). Is uvicorn running?"})
    else:
        if r.status_code != 200:
            history.append({"role": "assistant", "content": f"⚠️ {error_text(r)}"})
        else:
            b = r.json()
            history.append({
                "role": "assistant", "content": b["answer"], "citations": b["citations"], "cached": b["cached"],
                "request_id": b["request_id"], "pending": b["pending_action"],
                "pending_state": "open" if b["pending_action"] else None,
            })
    st.rerun()
