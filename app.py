from datetime import date
import hashlib
import json
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
import streamlit as st

load_dotenv()

from Test import (
    DEFAULT_AS_OF,
    DEFAULT_CACHE_PATH,
    DEFAULT_CONTACTS_CSV,
    DEFAULT_INTERACTIONS_CSV,
    GAMMA_RELEVANCE,
    LLM_SYSTEM_INSTRUCTION,
    POLICY_REGIMES,
    append_interaction,
    build_prompt_with_history,
    ensure_csv_files,
    generate_draft,
    load_cache,
    load_queue_from_csvs,
    run_sensitivity_comparison,
)

st.set_page_config(page_title="Outreach Queue & Draft Studio", layout="wide")
ensure_csv_files(DEFAULT_CONTACTS_CSV, DEFAULT_INTERACTIONS_CSV)

if "client" not in st.session_state:
    api_key = os.getenv("GEMINI_API_KEY")
    if api_key:
        try:
            st.session_state.client = genai.Client(api_key=api_key)
        except Exception:
            st.session_state.client = None
    else:
        st.session_state.client = None

st.title("Outreach Queue & Draft Studio")

with st.sidebar:
    as_of = st.date_input("As-of date", value=DEFAULT_AS_OF)
    policy = st.selectbox("Policy regime", list(POLICY_REGIMES.keys()), index=0)
    due_only = st.checkbox("Show due contacts only", value=False)
    hide_abandoned = st.checkbox("Hide abandoned contacts", value=False)

    if st.button("Show policy comparison"):
        sens_df = run_sensitivity_comparison(
            DEFAULT_CONTACTS_CSV,
            DEFAULT_INTERACTIONS_CSV,
            as_of=as_of,
        )
        if not sens_df.empty:
            contacts_df = load_queue_from_csvs(
                DEFAULT_CONTACTS_CSV,
                DEFAULT_INTERACTIONS_CSV,
                as_of=as_of,
            )
            if "last_contact" in contacts_df.columns:
                sens_df = sens_df.merge(
                    contacts_df[["contact_id", "last_contact"]],
                    on="contact_id",
                    how="left",
                )

            policy_cols = [
                col
                for col in [
                    "name",
                    "last_contact",
                    "closeness",
                    "relevance",
                    "baseline_due",
                    "baseline_abandoned",
                    "aggressive_networking_due",
                    "aggressive_networking_abandoned",
                    "relaxed_personal_due",
                    "relaxed_personal_abandoned",
                ]
                if col in sens_df.columns
            ]
            st.subheader("Policy Comparison")
            st.dataframe(sens_df[policy_cols], use_container_width=True)

l0, beta, thresh = POLICY_REGIMES[policy]
queue_df = load_queue_from_csvs(
    DEFAULT_CONTACTS_CSV,
    DEFAULT_INTERACTIONS_CSV,
    as_of=as_of,
    lambda_0=l0,
    beta_closeness=beta,
    gamma_relevance=GAMMA_RELEVANCE,
    decay_threshold=thresh,
)

if queue_df.empty:
    st.warning("No contacts with interactions found.")
    st.stop()

view_df = queue_df.copy()
if due_only:
    view_df = view_df[view_df["is_due"]]
if hide_abandoned:
    view_df = view_df[~view_df["is_abandoned"]]
view_df = view_df.reset_index(drop=True)

st.subheader("Ranked Follow-Up Queue")
essential_queue_cols = [
    col
    for col in [
        "name",
        "last_contact",
        "closeness",
        "relevance",
        "is_due",
        "is_abandoned",
    ]
    if col in view_df.columns
]
st.dataframe(view_df[essential_queue_cols], use_container_width=True)

if view_df.empty:
    st.info("No contacts match the active filters.")
    st.stop()

selected_name = st.selectbox("Inspect contact", view_df["name"].tolist())
row = view_df[view_df["name"] == selected_name].iloc[0].copy()

st.subheader("Rationale & Interaction History")
st.write(
    f"**How we met:** {row['how_we_met'] or 'Not specified'} | "
    f"**Closeness:** {row['closeness']}/5 | "
    f"**Relevance:** {row['relevance']}/5 | "
    f"**Last Contact:** {row['last_contact']}"
)
st.write(
    f"**Status:** {'Abandoned' if row['is_abandoned'] else ('Due' if row['is_due'] else 'Not yet due')} | "
    f"**Trailing one-sided:** {row['consecutive_unanswered']}"
)

for item in row["recent_history"]:
    mut = item.get("mutuality", "unknown")
    st.caption(f"- [{item.get('date', '')} via {item.get('channel', '')}, {mut}] {item.get('notes', '')}")

st.markdown("#### Draft Generation")
custom_instructions = st.text_input(
    "Additional prompt guidance (optional)",
    value="",
    placeholder="e.g., Ask how their analytics pipeline project is going...",
    help="Appends extra context to the interaction history passed to Gemini for this draft.",
)

if custom_instructions.strip():
    row["recent_history"] = list(row["recent_history"]) + [
        {
            "date": date.today().isoformat(),
            "channel": "user_instruction",
            "mutuality": "mutual",
            "notes": f"Additional context from user: {custom_instructions.strip()}",
        }
    ]

draft_state_key = (
    f"draft_{row['contact_id']}_{row['last_contact']}_{policy}_"
    f"{hashlib.sha256(custom_instructions.strip().encode('utf-8')).hexdigest()[:8]}"
)

col_gen1, col_gen2 = st.columns(2)
with col_gen1:
    generate_clicked = st.button("Generate / Load Draft")
with col_gen2:
    regenerate_clicked = st.button("Force Re-generate (Bypass Cache)")

if generate_clicked or regenerate_clicked:
    cache_file = Path(DEFAULT_CACHE_PATH)
    cache = load_cache(cache_file)

    if regenerate_clicked:
        prompt = build_prompt_with_history(row)
        sig = hashlib.sha256(
            f"{LLM_SYSTEM_INSTRUCTION}\n---\n{prompt}".encode("utf-8")
        ).hexdigest()[:16]
        cache_key = f"{str(row['name']).strip()}::{sig}"
        if cache_key in cache:
            del cache[cache_key]
            cache_file.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    draft_result = generate_draft(
        row,
        st.session_state.client,
        cache,
        cache_file,
    )
    if len(draft_result) == 3:
        draft_text, was_cached, is_fallback = draft_result
    else:
        draft_text, was_cached = draft_result
        is_fallback = "What are you focused on right now?" in draft_text

    st.session_state[draft_state_key] = draft_text

    if is_fallback:
        st.error("⚠️ Daily quota exhausted (429) or API error across models. Showing fallback template.")
    elif was_cached:
        st.info("Loaded from cache.")
    else:
        st.success("Generated fresh draft via Gemini.")

edited_draft = st.text_area(
    "Draft (review & edit before sending)",
    value=st.session_state.get(draft_state_key, ""),
    height=200,
)
st.session_state[draft_state_key] = edited_draft

col1, col2, col3 = st.columns(3)
with col1:
    checkin_date = st.date_input("Check-in date", value=date.today())
with col2:
    channel = st.text_input("Channel", value="email")
with col3:
    mutuality = st.selectbox("Mutuality", ["one_sided", "mutual"], index=0)

checkin_note = st.text_input(
    "Check-in note to log when approved",
    value=f"Approved & sent check-in ({policy})",
)

if st.button("Approve & Log Check-In"):
    saved = append_interaction(
        contact_name=selected_name,
        checkin_date=checkin_date,
        notes=checkin_note,
        channel=channel,
        mutuality=mutuality,
    )
    if saved:
        st.success(f"Logged check-in for {selected_name}. Rerun or change date to refresh queue.")
    else:
        st.error(f"Could not find {selected_name} in contacts CSV.")
