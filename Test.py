import argparse
from datetime import date
import json
import math
from pathlib import Path
import time
from dotenv import load_dotenv
from google import genai
from google.genai import types
import pandas as pd
from pydantic import BaseModel, Field
from tenacity import retry, stop_after_attempt, wait_exponential

load_dotenv()

DEFAULT_CONTACTS_CSV = Path("contacts.csv")
DEFAULT_INTERACTIONS_CSV = Path("interactions.csv")
DEFAULT_CACHE_PATH = Path(".drafts_cache.json")
DEFAULT_AS_OF = date(2026, 11, 27)

CANDIDATE_MODELS = ["gemini-3.8-flash"]
TRANSIENT_MARKERS = ("503", "404", "UNAVAILABLE", "NOT_FOUND")

LAMBDA_0 = 0.04
BETA_CLOSENESS = 0.30
HALF_LIFE_THRESHOLD = 0.50

POLICY_REGIMES: dict[str, tuple[float, float, float]] = {
    "baseline": (0.04, 0.30, 0.50),
    "aggressive_networking": (0.08, 0.30, 0.50),
    "relaxed_personal": (0.02, 0.50, 0.50),
}

LLM_SYSTEM_INSTRUCTION = """You draft concise, genuine check-in emails from Aaron.

Tone Guidelines:
- Closeness 1-2 (Mentors / Industry / Weak ties): Respectful, concise, intellectually curious. Acknowledge their time is valuable.
- Closeness 3-5 (Peers / Classmates / Friends): Warm, casual, collegial. Sound like a real college senior emailing a peer ("Hey [Name]", natural punctuation, zero corporate jargon).

Content Rules:
- NEVER use generic filler: 
- NEVER state time elapsed since last contact.
- THE BRIDGE RULE: Connect their recent interaction note or how you met to a concrete thought or current context instead of merely repeating the note back.
- THE LOW-FRICTION QUESTION: End with ONE specific, easy-to-answer question about their project, grad school, or current focus. Avoid open-ended burdens like "let me know when you have time to catch up."
- Do not invent facts, meetings, or details not present in the provided history.
- Keep the email body strictly under 60 words."""

STARTER_CONTACTS = [
    {"contact_id": 1, "name": "Jordan Rivera", "how_we_met": "Data science meetup", "closeness": 2, "importance": 4},
    {"contact_id": 2, "name": "Elena Garcia", "how_we_met": "Stats study group", "closeness": 3, "importance": 3},
    {"contact_id": 3, "name": "Priya Nair", "how_we_met": "Summer internship cohort", "closeness": 4, "importance": 5},
    {"contact_id": 4, "name": "Hannah Morales", "how_we_met": "Industry speaker Q&A", "closeness": 1, "importance": 5},
    {"contact_id": 5, "name": "Liam Chen", "how_we_met": "Capstone project team", "closeness": 5, "importance": 5},
    {"contact_id": 6, "name": "Tessa Lind", "how_we_met": "Close college friend", "closeness": 5, "importance": 2},
    {"contact_id": 7, "name": "Samir Patel", "how_we_met": "Mutual friend intro", "closeness": 1, "importance": 2},
    {"contact_id": 8, "name": "Bret Jackson", "how_we_met": "Alumni networking panel", "closeness": 1, "importance": 4},
    {"contact_id": 9, "name": "Max Robben", "how_we_met": "Jazz combo / campus group", "closeness": 5, "importance": 2},
    {"contact_id": 10, "name": "Luke Morris", "how_we_met": "College friend group", "closeness": 5, "importance": 2},
    {"contact_id": 11, "name": "Devon Brooks", "how_we_met": "Previous campus workshop", "closeness": 3, "importance": 3},
]

STARTER_INTERACTIONS = [
    {"interaction_id": 101, "contact_id": 1, "date": "2026-05-10", "channel": "in_person", "notes": "Met at Twin Cities data meetup; discussed transit open data"},
    {"interaction_id": 102, "contact_id": 1, "date": "2026-08-15", "channel": "email", "notes": "Talked about transit data pipelines and grad school plans"},
    {"interaction_id": 103, "contact_id": 2, "date": "2026-06-01", "channel": "in_person", "notes": "Formed study group for applied stats"},
    {"interaction_id": 104, "contact_id": 2, "date": "2026-09-05", "channel": "email", "notes": "Compared notes on regression models and capstone ideas"},
    {"interaction_id": 105, "contact_id": 3, "date": "2026-08-10", "channel": "slack", "notes": "Finished internship presentations"},
    {"interaction_id": 106, "contact_id": 3, "date": "2026-10-20", "channel": "email", "notes": "Working on analytics tooling; mentioned sharing resources"},
    {"interaction_id": 107, "contact_id": 4, "date": "2026-10-11", "channel": "linkedin", "notes": "Discussed analytics consulting career paths after speaker panel"},
    {"interaction_id": 108, "contact_id": 5, "date": "2026-11-01", "channel": "in_person", "notes": "Coordinated pipeline milestones and project scope"},
    {"interaction_id": 109, "contact_id": 6, "date": "2026-11-05", "channel": "in_person", "notes": "Quick coffee catch-up between classes"},
    {"interaction_id": 110, "contact_id": 7, "date": "2026-11-10", "channel": "in_person", "notes": "Brief coffee chat about entry-level roles"},
    {"interaction_id": 111, "contact_id": 8, "date": "2026-11-24", "channel": "linkedin", "notes": "Asked about data engineering team structure"},
    {"interaction_id": 112, "contact_id": 9, "date": "2026-11-24", "channel": "in_person", "notes": "Rehearsal and weekend plans"},
    {"interaction_id": 113, "contact_id": 10, "date": "2026-11-24", "channel": "in_person", "notes": "Caught up on classes and apartment life"},
    {"interaction_id": 114, "contact_id": 11, "date": "2026-11-25", "channel": "in_person", "notes": "Talked about SQL workflows and summer plans"},
]


class OutreachDraft(BaseModel):
    subject: str = Field(description="Clear, 3 to 6 word email subject line without brackets")
    body: str = Field(description="Complete email text including greeting, body, and sign-off (from Aaron), under 60 words")
    tone_rationale: str = Field(description="Brief 3 to 6 word description of the tone applied")


# ==========================================
# 1. Decay & Urgency Scoring (0-10 Scale)
# ==========================================

def compute_urgency(
    days_since: int,
    closeness: int,
    importance: int,
    lambda_0: float = LAMBDA_0,
    beta_closeness: float = BETA_CLOSENESS,
    decay_threshold: float = HALF_LIFE_THRESHOLD,
) -> tuple[float, int, float, float, bool]:
    """Return (decay_rate, half_life_days, decay_fraction, urgency_score_0_to_10, is_due)."""
    clamped = max(1, min(5, int(closeness)))
    decay_rate = max(0.001, round(lambda_0 * math.exp(-beta_closeness * (clamped - 1)), 4))
    half_life_days = round(math.log(2) / decay_rate)
    decay_fraction = round(1.0 - math.exp(-decay_rate * max(0, days_since)), 4)
    urgency = round((int(importance) / 5.0) * decay_fraction * 10.0, 2)
    is_due = (decay_fraction >= decay_threshold) and not (int(importance) == 1 and clamped <= 2)
    return decay_rate, half_life_days, decay_fraction, urgency, is_due


# ==========================================
# 2. Cache & LLM Generation
# ==========================================

def load_cache(cache_path: Path) -> dict:
    if not cache_path.exists():
        return {}
    try:
        return json.loads(cache_path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def format_fallback_draft(first_name: str, message: str) -> str:
    return f"Subject: Checking in\n\nHi {first_name},\n\n[{message}]\n\nBest,\nAaron"


def build_prompt_with_history(row: pd.Series) -> str:
    how_we_met = "" if pd.isna(row["how_we_met"]) else str(row["how_we_met"]).strip()
    recent_history = row.get("recent_history") or []
    history_lines = [
        f"- [{item.get('date', '')} via {item.get('channel', '')}] {'' if pd.isna(item.get('notes')) else str(item.get('notes')).strip() or 'No notes'}"
        for item in recent_history
    ]
    history_block = "\n".join(history_lines) if history_lines else "- None recorded"

    return (
        f"Recipient name: {str(row['name']).strip()}\n"
        f"How we met: {how_we_met or 'not specified'}\n"
        f"Closeness (1-5): {int(row['closeness'])}\n"
        f"Importance (1-5): {int(row['importance'])}\n"
        f"Recent interactions (oldest to newest):\n{history_block}\n"
    )


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=2, min=2, max=10), reraise=True)
def _call_gemini_api(client, model_name: str, prompt: str) -> OutreachDraft:
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
        config=types.GenerateContentConfig(
            system_instruction=LLM_SYSTEM_INSTRUCTION,
            temperature=0.7,
            response_mime_type="application/json",
            response_schema=OutreachDraft,
        ),
    )
    return OutreachDraft.model_validate_json(response.text)


def generate_draft(row: pd.Series, client, cache: dict, cache_path: Path) -> tuple[str, bool]:
    """Return (formatted_draft_text, is_cached) using cache first, then structured Gemini output."""
    first_name = str(row["name"]).strip().split()[0]
    cache_key = f"{str(row['name']).strip()}::{str(row['last_contact']).strip()}"

    if cache_key in cache:
        cached = cache[cache_key]
        return f"Subject: {cached['subject']}\n\n{cached['body']}", True

    if client is None:
        return format_fallback_draft(first_name, "Draft skipped: set GEMINI_API_KEY in .env to generate live drafts."), False

    prompt = build_prompt_with_history(row)
    last_error: Exception | None = None

    for model_name in CANDIDATE_MODELS:
        try:
            draft_obj = _call_gemini_api(client, model_name, prompt)
            cache[cache_key] = draft_obj.model_dump()
            cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")
            return f"Subject: {draft_obj.subject}\n\n{draft_obj.body}", False
        except Exception as e:
            last_error = e
            if any(marker in str(e) for marker in TRANSIENT_MARKERS):
                time.sleep(1)
                continue
            return format_fallback_draft(first_name, f"Error generating draft ({model_name}): {e}"), False

    detail = f" ({last_error})" if last_error is not None else ""
    return format_fallback_draft(first_name, f"Draft temporarily unavailable across candidate models{detail}."), False


# ==========================================
# 3. Relational CSV Storage & Queue Logic
# ==========================================

def ensure_csv_files(contacts_path: Path, interactions_path: Path) -> None:
    if not contacts_path.exists():
        pd.DataFrame(STARTER_CONTACTS).to_csv(contacts_path, index=False)
        print(f"Created starter contacts CSV at {contacts_path} with {len(STARTER_CONTACTS)} contacts.")

    if not interactions_path.exists():
        pd.DataFrame(STARTER_INTERACTIONS).to_csv(interactions_path, index=False)
        print(f"Created starter interactions CSV at {interactions_path} with {len(STARTER_INTERACTIONS)} interactions.")


def load_queue_from_csvs(
    contacts_path: Path = DEFAULT_CONTACTS_CSV,
    interactions_path: Path = DEFAULT_INTERACTIONS_CSV,
    as_of: date = DEFAULT_AS_OF,
    lambda_0: float = LAMBDA_0,
    beta_closeness: float = BETA_CLOSENESS,
    decay_threshold: float = HALF_LIFE_THRESHOLD,
) -> pd.DataFrame:
    """Join contacts with interaction history and rank by urgency score (0 to 10)."""
    contacts_df = pd.read_csv(contacts_path)
    interactions_df = pd.read_csv(interactions_path)
    if interactions_df.empty:
        return pd.DataFrame()

    interactions_df["date"] = pd.to_datetime(interactions_df["date"]).dt.date
    interactions_df = interactions_df.sort_values(["contact_id", "date", "interaction_id"])

    rows = []
    for _, c in contacts_df.iterrows():
        c_id = int(c["contact_id"])
        history = interactions_df[interactions_df["contact_id"] == c_id]
        if history.empty:
            continue

        last_contact_date = history.iloc[-1]["date"]
        days_since = max(0, (as_of - last_contact_date).days)
        rate, half_life_days, decay_fraction, urgency, is_due = compute_urgency(
            days_since=days_since,
            closeness=int(c["closeness"]),
            importance=int(c["importance"]),
            lambda_0=lambda_0,
            beta_closeness=beta_closeness,
            decay_threshold=decay_threshold,
        )

        rows.append({
            "contact_id": c_id,
            "name": str(c["name"]).strip(),
            "how_we_met": "" if pd.isna(c["how_we_met"]) else str(c["how_we_met"]).strip(),
            "closeness": int(c["closeness"]),
            "importance": int(c["importance"]),
            "last_contact": last_contact_date.isoformat(),
            "days_since_contact": days_since,
            "half_life_days": half_life_days,
            "decay_rate": rate,
            "decay_fraction": decay_fraction,
            "urgency_score": urgency,
            "is_due": is_due,
            "recent_history": history.tail(2)[["date", "channel", "notes"]].to_dict("records"),
        })

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(["urgency_score", "importance"], ascending=[False, False]).reset_index(drop=True)


def run_sensitivity_comparison(
    contacts_path: Path = DEFAULT_CONTACTS_CSV,
    interactions_path: Path = DEFAULT_INTERACTIONS_CSV,
    as_of: date = DEFAULT_AS_OF,
) -> pd.DataFrame:
    """Compare urgency scores (0 to 10) and due flags across configured policy regimes."""
    merged: pd.DataFrame | None = None

    for regime_name, (l0, beta, thresh) in POLICY_REGIMES.items():
        df = load_queue_from_csvs(contacts_path, interactions_path, as_of, l0, beta, thresh)
        sub = df[["contact_id", "name", "closeness", "importance", "days_since_contact", "half_life_days", "urgency_score", "is_due"]].rename(
            columns={
                "half_life_days": f"{regime_name}_t50",
                "urgency_score": f"{regime_name}_urgency",
                "is_due": f"{regime_name}_due",
            }
        )
        merged = sub if merged is None else merged.merge(
            sub[["contact_id", f"{regime_name}_t50", f"{regime_name}_urgency", f"{regime_name}_due"]],
            on="contact_id",
        )

    return pd.DataFrame() if merged is None else merged.sort_values("baseline_urgency", ascending=False).reset_index(drop=True)


def append_interaction(
    contact_name: str,
    checkin_date: date,
    notes: str | None = None,
    channel: str = "email",
    contacts_path: Path = DEFAULT_CONTACTS_CSV,
    interactions_path: Path = DEFAULT_INTERACTIONS_CSV,
    dry_run: bool = False,
) -> bool:
    """Append a new interaction row for a contact in interactions.csv."""
    contacts_df = pd.read_csv(contacts_path)
    matches = contacts_df[contacts_df["name"].str.strip().str.lower() == contact_name.strip().lower()]
    if matches.empty:
        return False
    if dry_run:
        return True

    c_id = int(matches.iloc[0]["contact_id"])
    interactions_df = pd.read_csv(interactions_path)
    next_id = int(interactions_df["interaction_id"].max()) + 1 if not interactions_df.empty else 101
    new_entry = pd.DataFrame([{
        "interaction_id": next_id,
        "contact_id": c_id,
        "date": checkin_date.isoformat(),
        "channel": channel.strip() or "email",
        "notes": "" if notes is None else notes.strip(),
    }])
    pd.concat([interactions_df, new_entry], ignore_index=True).to_csv(interactions_path, index=False)
    return True


def export_queue_csv(queue_df: pd.DataFrame, out_path: Path) -> None:
    """Save computed queue metrics (including half_life_days and 0-10 urgency_score) to CSV."""
    if queue_df.empty:
        pd.DataFrame().to_csv(out_path, index=False)
        return
    export_cols = [
        "contact_id",
        "name",
        "how_we_met",
        "closeness",
        "importance",
        "last_contact",
        "days_since_contact",
        "half_life_days",
        "decay_rate",
        "decay_fraction",
        "urgency_score",
        "is_due",
    ]
    queue_df[export_cols].to_csv(out_path, index=False)


def export_drafts_to_file(draft_records: list[dict], out_path: Path, as_of: date) -> None:
    """Write generated drafts without making duplicate API calls."""
    lines = [
        f"=== Outreach Drafts Review ({as_of.isoformat()}) ===",
        f"Total Contacts Due: {len(draft_records)}",
        "=" * 50,
        "",
    ]
    for item in draft_records:
        lines.extend([
            (
                f"[{item['index']}] {item['name']} | Closeness: {item['closeness']} | "
                f"Importance: {item['importance']} | Half-Life: {item['half_life_days']}d | "
                f"Urgency: {item['urgency_score']}/10"
            ),
            "-" * 50,
            item["draft"],
            "\n" + "=" * 50 + "\n",
        ])
    out_path.write_text("\n".join(lines), encoding="utf-8")


# ==========================================
# 4. CLI Entry Point
# ==========================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Relationship outreach queue and draft generator.")
    parser.add_argument("--contacts-csv", type=Path, default=DEFAULT_CONTACTS_CSV)
    parser.add_argument("--interactions-csv", type=Path, default=DEFAULT_INTERACTIONS_CSV)
    parser.add_argument("--as-of", type=str, default=DEFAULT_AS_OF.isoformat())
    parser.add_argument("--due-only", action="store_true")
    parser.add_argument("--contact", type=str, default=None)
    parser.add_argument("--limit", type=int, default=None, help="Cap number of due contacts drafted (top-K by urgency)")
    parser.add_argument("--check-in", type=str, default=None)
    parser.add_argument("--note", type=str, default=None)
    parser.add_argument("--channel", type=str, default="email")
    parser.add_argument("--sensitivity", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--export-queue", type=Path, default=None, help="Export ranked queue table (with half_life_days) to CSV")
    parser.add_argument("--save-drafts", nargs="?", const="drafts.txt", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ref_date = date.fromisoformat(args.as_of)
    ensure_csv_files(args.contacts_csv, args.interactions_csv)

    if args.sensitivity:
        sens_df = run_sensitivity_comparison(args.contacts_csv, args.interactions_csv, ref_date)
        print(f"=== Policy Sensitivity Comparison (as of {ref_date.isoformat()}) ===")
        print("No contacts or interactions found." if sens_df.empty else sens_df.to_string(index=False))
        raise SystemExit(0)

    if args.check_in:
        updated = append_interaction(args.check_in, ref_date, args.note, args.channel, args.contacts_csv, args.interactions_csv, args.dry_run)
        prefix = "[DRY RUN] Would log check-in for" if args.dry_run else "Logged check-in for"
        msg = f"{prefix} '{args.check_in}' on {ref_date.isoformat()} in {args.interactions_csv}." if updated else f"No contact named '{args.check_in}' found in {args.contacts_csv}."
        print(msg)

    queue = load_queue_from_csvs(args.contacts_csv, args.interactions_csv, ref_date)
    if args.contact:
        queue = queue[queue["name"].str.lower() == args.contact.strip().lower()].reset_index(drop=True)

    display_queue = queue[queue["is_due"]].reset_index(drop=True) if args.due_only else queue
    print(f"=== Outreach Queue (as of {ref_date.isoformat()}) ===")
    if display_queue.empty:
        print("No matching contacts.")
    else:
        print(display_queue[["name", "importance", "closeness", "days_since_contact", "half_life_days", "decay_rate", "decay_fraction", "urgency_score", "is_due"]])

    if args.export_queue is not None:
        export_queue_csv(display_queue, args.export_queue)
        print(f"\nExported queue CSV to '{args.export_queue}'.")

    due_for_drafts = queue if args.contact else queue[queue["is_due"]].reset_index(drop=True)
    if args.limit is not None and args.limit >= 0:
        due_for_drafts = due_for_drafts.head(args.limit).reset_index(drop=True)

    print(f"\nTotal Contacts Due for Outreach: {len(due_for_drafts)}")

    generated_records: list[dict] = []
    if not due_for_drafts.empty:
        try:
            client = genai.Client()
        except Exception:
            client = None

        drafts_cache = load_cache(DEFAULT_CACHE_PATH)
        print("\n" + "=" * 50 + "\n=== Generated Drafts for Due Contacts ===\n" + "=" * 50)

        for idx, row in due_for_drafts.iterrows():
            draft_text, was_cached = generate_draft(row, client, drafts_cache, DEFAULT_CACHE_PATH)
            cache_tag = " (cached)" if was_cached else ""
            print(f"\n--- [Contact {idx + 1}] {row['name']} (Closeness: {row['closeness']}, Importance: {row['importance']}, Half-Life: {row['half_life_days']}d, Urgency: {row['urgency_score']}/10){cache_tag} ---\n{draft_text}")
            generated_records.append({
                "index": idx + 1,
                "name": row["name"],
                "closeness": row["closeness"],
                "importance": row["importance"],
                "half_life_days": row["half_life_days"],
                "urgency_score": row["urgency_score"],
                "draft": draft_text,
            })
            if not was_cached:
                time.sleep(0.5)

        if args.save_drafts:
            export_path = Path(args.save_drafts)
            export_drafts_to_file(generated_records, export_path, ref_date)
            print(f"\nSaved {len(generated_records)} draft(s) to '{export_path}' without duplicate API requests.")
