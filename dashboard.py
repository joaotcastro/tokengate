#!/usr/bin/env python3
"""
TokenGate Dashboard — Simple metrics viewer.
Run: streamlit run dashboard.py
"""

import sqlite3
from pathlib import Path
import streamlit as st

DB_PATH = Path("~/.openclaw/token-gate/tokengate.db").expanduser()

st.set_page_config(page_title="TokenGate", layout="wide")
st.title("🚪 TokenGate — Metrics Dashboard")

if not DB_PATH.exists():
    st.warning("No data yet. Start the proxy and make some requests.")
    st.stop()

db = sqlite3.connect(str(DB_PATH))

# ── KPIs ──────────────────────────────────────────────────────────────────────
cols = st.columns(4)

row = db.execute("""
    SELECT COUNT(*), SUM(saved_tokens), SUM(target_tokens_in), SUM(target_tokens_out)
    FROM requests
""").fetchone()

total_reqs = row[0] or 0
total_saved = row[1] or 0
total_in = row[2] or 0
total_out = row[3] or 0

cols[0].metric("Requests", f"{total_reqs:,}")
cols[1].metric("Tokens Saved", f"{total_saved:,}")
cols[2].metric("Input Tokens", f"{total_in:,}")
cols[3].metric("Output Tokens", f"{total_out:,}")

# ── Daily chart ───────────────────────────────────────────────────────────────
st.subheader("Daily Savings")
daily = db.execute("""
    SELECT date(created_at, 'unixepoch', 'localtime') as day,
           SUM(saved_tokens) as saved,
           COUNT(*) as reqs
    FROM requests
    GROUP BY day
    ORDER BY day DESC
    LIMIT 14
""").fetchall()

if daily:
    import pandas as pd
    df = pd.DataFrame(daily, columns=["day", "saved", "requests"])
    df = df.sort_values("day")
    st.bar_chart(df.set_index("day")["saved"])

# ── Recent requests ───────────────────────────────────────────────────────────
st.subheader("Recent Requests")
recent = db.execute("""
    SELECT conversation_id, model, original_tokens, compressed_tokens, saved_tokens,
           duration_ms, datetime(created_at, 'unixepoch', 'localtime') as dt
    FROM requests
    ORDER BY created_at DESC
    LIMIT 20
""").fetchall()

if recent:
    import pandas as pd
    df = pd.DataFrame(recent, columns=[
        "conv", "model", "orig", "comp", "saved", "ms", "time"
    ])
    st.dataframe(df, use_container_width=True)

# ── Savings breakdown ───────────────────────────────────────────────────────────
st.subheader("Compression Methods")
methods = db.execute("""
    SELECT compression_method, COUNT(*), SUM(saved_tokens)
    FROM requests
    GROUP BY compression_method
""").fetchall()

if methods:
    for m, cnt, saved in methods:
        st.write(f"**{m or 'none'}**: {cnt} requests, {saved:,} tokens saved")

st.caption(f"DB: {DB_PATH}")
