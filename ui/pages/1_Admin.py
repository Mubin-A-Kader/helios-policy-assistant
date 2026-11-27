"""Admin: upload policies, watch indexing status, change who can see each document."""

import httpx
import pandas as pd
import streamlit as st

from client import call, error_text
from policyassist.config import get_settings
from policyassist.users import load_users

st.set_page_config(page_title="Admin · Helios", page_icon="🗂️", layout="wide")
st.title("🗂️ Policy documents")

users = load_users()
admins = [u for u, v in users.items() if v.role == "admin"]
admin = st.sidebar.selectbox("Admin", admins)
known_groups = sorted({g for u in users.values() for g in u.groups} | {"managers", "hr"})

try:
    resp = call("GET", "/admin/documents", admin)
except httpx.HTTPError as exc:
    st.error(f"API not reachable ({exc}). Is uvicorn running?")
    st.stop()
if resp.status_code != 200:
    st.error(error_text(resp))
    st.stop()
docs = resp.json()

with st.form("upload", clear_on_submit=True):
    st.subheader("Upload a policy")
    file = st.file_uploader(f"PDF or Markdown, max {get_settings().max_upload_mb} MB", type=["pdf", "md"])
    groups = st.multiselect("Who can see it", known_groups, default=["all"])
    if st.form_submit_button("Upload") and file:
        r = call("POST", "/admin/documents", admin, files={"file": (file.name, file.getvalue())},
                 data={"groups": ",".join(groups)})
        if r.status_code == 202:
            st.success(f"Queued '{r.json()['doc_id']}'. Indexing runs in the background.")
        else:
            st.error(error_text(r))

st.subheader("Documents")
if st.button("🔄 Refresh"):
    st.rerun()
icons = {"ready": "🟢 ready", "indexing": "🟡 indexing", "queued": "⚪ queued", "failed": "🔴 failed"}
table = pd.DataFrame([{
    "doc_id": d["doc_id"], "title": d["title"], "status": icons.get(d["status"], d["status"]),
    "groups": ", ".join(d["groups"]), "source": d["source"], "chunks": d["chunks"],
    "updated": (d["updated_at"] or "")[:19], "error": d["error"] or "",
} for d in docs])
st.dataframe(table, hide_index=True, width="stretch")

if docs:
    st.subheader("Change access or remove")
    ids = [d["doc_id"] for d in docs if d["source"] == "upload"]
    st.caption("Corpus documents are managed in corpus/acl.yaml and the corpus folder; only uploads can be edited here.")
if docs and ids:
    doc_id = st.selectbox("Document", ids)
    current = next(d for d in docs if d["doc_id"] == doc_id)
    new_groups = st.multiselect("Groups", sorted(set(known_groups) | set(current["groups"])),
                                default=current["groups"], key=f"g-{doc_id}")
    left, right = st.columns(2)
    if left.button("Save access (applies instantly)"):
        r = call("PATCH", f"/admin/documents/{doc_id}", admin, json={"groups": new_groups})
        if r.status_code == 200:
            st.success("Saved.")
        else:
            st.error(error_text(r))
    sure = right.checkbox(f"Yes, delete '{doc_id}'")
    if right.button("Delete", disabled=not sure):
        r = call("DELETE", f"/admin/documents/{doc_id}", admin)
        if r.status_code == 204:
            st.success("Deleted.")
        else:
            st.error(error_text(r))
