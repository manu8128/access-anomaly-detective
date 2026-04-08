"""
normaliser.py
-------------
Reads the four raw CSVs from data/raw/, joins them relationally,
and produces two outputs in data/processed/:

  1. user_chunks.json   — one rich text chunk per user, ready for embedding
  2. metadata_store.json — structured metadata per user for Qdrant payload
                           (used for filtered queries like "all Finance users")

Design principle:
  A chunk is NOT a CSV row. It is a self-contained natural-language summary
  of one user's complete access posture. When the retriever fetches a chunk,
  it gets everything needed to answer questions about that user — no joins
  required at query time.

Chunk anatomy:
  [IDENTITY]   name, department, job title, status, location
  [ROLES]      each role with system, sensitivity, SoD conflicts, last used
  [ACTIVITY]   access log summary — systems used, action counts, last login,
               after-hours flag
  [RISK FLAGS] any anomaly types detected in the data (ground truth labels)
               These are included so the LLM can reason about risk directly.

Usage:
    python ingestion/normaliser.py
"""

import os
import json
import pandas as pd
from datetime import datetime, date
from collections import defaultdict

RAW_DIR       = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
PROCESSED_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

TODAY = date(2024, 12, 31)   # fixed reference date — matches generator

# ---------------------------------------------------------------------------
# LOAD RAW DATA
# ---------------------------------------------------------------------------

def load_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("  Loading raw CSVs...")

    users = pd.read_csv(os.path.join(RAW_DIR, "users.csv"))
    roles = pd.read_csv(os.path.join(RAW_DIR, "roles.csv"))
    user_roles = pd.read_csv(os.path.join(RAW_DIR, "user_roles.csv"))
    logs = pd.read_csv(os.path.join(RAW_DIR, "access_logs.csv"))

    # Parse dates — keep as strings too for display but compute deltas
    users["hire_date"] = pd.to_datetime(users["hire_date"])
    users["termination_date"] = pd.to_datetime(users["termination_date"], errors="coerce")
    user_roles["granted_date"] = pd.to_datetime(user_roles["granted_date"])
    user_roles["last_used_date"] = pd.to_datetime(user_roles["last_used_date"], errors="coerce")
    logs["timestamp"] = pd.to_datetime(logs["timestamp"])

    print(f"    users       : {len(users)} rows")
    print(f"    roles       : {len(roles)} rows")
    print(f"    user_roles  : {len(user_roles)} rows")
    print(f"    access_logs : {len(logs)} rows")

    return users, roles, user_roles, logs

# ---------------------------------------------------------------------------
# BUILD ROLE LOOKUP (role_id -> enriched role dict)
# ---------------------------------------------------------------------------

def build_role_lookup(roles: pd.DataFrame) -> dict:
    """
    Returns a dict: role_id -> {name, system, sensitivity, sod_conflict_names, description}
    Pre-resolves SoD conflict role_ids to role names for readable chunks.
    """
    id_to_name = dict(zip(roles["role_id"], roles["role_name"]))

    lookup = {}
    for _, row in roles.iterrows():
        conflicts_raw = str(row.get("sod_conflicts", "") or "")
        conflict_ids = [c.strip() for c in conflicts_raw.split("|") if c.strip()]
        conflict_names = [id_to_name.get(cid, cid) for cid in conflict_ids]

        lookup[row["role_id"]] = {
            "role_name":      row["role_name"],
            "system":         row["system"],
            "sensitivity":    row["sensitivity"],
            "department_hint":row.get("department_hint", "Any"),
            "description":    row.get("description", ""),
            "sod_conflicts":  conflict_names,   # resolved to names
        }

    return lookup

# ---------------------------------------------------------------------------
# BUILD LOG SUMMARY PER USER
# ---------------------------------------------------------------------------

def build_log_summaries(logs: pd.DataFrame) -> dict:
    """
    Returns a dict: user_id -> {
        total_actions, systems_accessed, last_login, action_breakdown,
        denied_count, after_hours_count, anomaly_types
    }
    """
    print("  Building log summaries per user...")
    summaries = {}

    for uid, grp in logs.groupby("user_id"):
        systems = sorted(grp["system"].dropna().unique().tolist())
        action_counts = grp["action"].value_counts().to_dict()
        denied = int((grp["status"] == "denied").sum())
        errors = int((grp["status"] == "error").sum())

        # After-hours = logs between 23:00-23:59 or 00:00-04:59
        after_hours_mask = grp["timestamp"].dt.hour.isin(list(range(0, 5)) + [23])
        after_hours_count = int(after_hours_mask.sum())

        last_login_ts = grp["timestamp"].max()
        last_login_str = last_login_ts.strftime("%Y-%m-%d %H:%M") if pd.notna(last_login_ts) else "never"

        # Days since last login
        days_since_login = (TODAY - last_login_ts.date()).days if pd.notna(last_login_ts) else 9999

        anomaly_types = grp.loc[grp["is_anomaly"] == True, "anomaly_type"].dropna().unique().tolist()

        summaries[uid] = {
            "total_actions":      len(grp),
            "systems_accessed":   systems,
            "last_login":         last_login_str,
            "days_since_login":   days_since_login,
            "action_breakdown":   action_counts,
            "denied_count":       denied,
            "error_count":        errors,
            "after_hours_count":  after_hours_count,
            "log_anomaly_types":  anomaly_types,
        }

    return summaries

# ---------------------------------------------------------------------------
# BUILD ROLE ASSIGNMENTS PER USER
# ---------------------------------------------------------------------------

def build_user_role_details(
    user_roles: pd.DataFrame,
    role_lookup: dict,
) -> dict:
    """
    Returns a dict: user_id -> list of enriched role assignment dicts.
    Each entry has role metadata + assignment-level info (granted date, last used, anomaly type).
    """
    print("  Building role assignment details per user...")
    result = defaultdict(list)

    for _, row in user_roles.iterrows():
        uid = str(row["user_id"])
        rid = str(row["role_id"])
        role_meta = role_lookup.get(rid, {})

        last_used = row["last_used_date"]
        if pd.isna(last_used):
            days_since_used = 9999
            last_used_str = "never"
        else:
            days_since_used = (TODAY - last_used.date()).days
            last_used_str = last_used.strftime("%Y-%m-%d")

        granted_date = row["granted_date"]
        granted_str = granted_date.strftime("%Y-%m-%d") if pd.notna(granted_date) else "unknown"

        is_dormant = days_since_used >= 90

        result[uid].append({
            "role_id":          rid,
            "role_name":        role_meta.get("role_name", rid),
            "system":           role_meta.get("system", "unknown"),
            "sensitivity":      role_meta.get("sensitivity", "unknown"),
            "sod_conflicts":    role_meta.get("sod_conflicts", []),
            "description":      role_meta.get("description", ""),
            "granted_date":     granted_str,
            "last_used_date":   last_used_str,
            "days_since_used":  days_since_used,
            "is_dormant":       is_dormant,
            "is_anomaly":       bool(row.get("is_anomaly", False)),
            "anomaly_type":     str(row.get("anomaly_type", "")) if pd.notna(row.get("anomaly_type")) else None,
        })

    return dict(result)

# ---------------------------------------------------------------------------
# DETECT ACTIVE SOD VIOLATIONS FOR A USER
# ---------------------------------------------------------------------------

def detect_sod_violations(role_assignments: list) -> list[dict]:
    """
    Given a list of role assignment dicts for one user, find any pairs
    where role A's sod_conflicts list contains role B's name.
    Returns a list of violation dicts: {role_a, role_b}
    """
    violations = []
    names = {r["role_name"] for r in role_assignments}

    for role in role_assignments:
        for conflict in role.get("sod_conflicts", []):
            if conflict in names and conflict != role["role_name"]:
                pair = tuple(sorted([role["role_name"], conflict]))
                violation = {"role_a": pair[0], "role_b": pair[1]}
                if violation not in violations:
                    violations.append(violation)

    return violations

# ---------------------------------------------------------------------------
# BUILD ONE TEXT CHUNK PER USER
# ---------------------------------------------------------------------------

def build_user_chunk(
    user: pd.Series,
    role_assignments: list,
    log_summary: dict,
    sod_violations: list,
) -> str:
    """
    Produces a structured natural-language chunk for one user.
    This is what gets embedded into Qdrant.

    Format is deliberately verbose and explicit — the embedding model
    needs enough signal to distinguish "Finance analyst with AP access"
    from "IT admin with AWS access". Terse chunks lose precision.
    """

    # ---- Identity block ----
    uid = user["user_id"]
    name = user["name"]
    dept = user["department"]
    title = user["job_title"]
    status = user["status"]
    location = user.get("location", "unknown")
    hire_date = user["hire_date"].strftime("%Y-%m-%d") if pd.notna(user["hire_date"]) else "unknown"
    term_date = user["termination_date"].strftime("%Y-%m-%d") if pd.notna(user.get("termination_date")) else None
    manager_id = user.get("manager_id", "")

    tenure_days = (TODAY - user["hire_date"].date()).days if pd.notna(user["hire_date"]) else 0

    lines = []
    lines.append(f"USER PROFILE: {name} ({uid})")
    lines.append(f"Department: {dept} | Job Title: {title} | Status: {status.upper()}")
    lines.append(f"Location: {location} | Hire Date: {hire_date} | Tenure: {tenure_days} days")
    if term_date:
        lines.append(f"Termination Date: {term_date}")
    if manager_id:
        lines.append(f"Reports To: {manager_id}")

    # ---- Risk flags block ----
    risk_flags = []

    if status == "terminated" and role_assignments:
        risk_flags.append("ORPHANED ACCOUNT — terminated user retains active role assignments")

    if sod_violations:
        for v in sod_violations:
            risk_flags.append(f"SOD VIOLATION — conflicting roles: {v['role_a']} and {v['role_b']}")

    dormant_roles = [r for r in role_assignments if r["is_dormant"]]
    if dormant_roles:
        role_names = ", ".join(r["role_name"] for r in dormant_roles[:5])
        risk_flags.append(
            f"DORMANT ACCESS — {len(dormant_roles)} role(s) unused for 90+ days: {role_names}"
        )

    # Over-privileged: analyst/senior analyst with critical roles
    if title in ("Analyst", "Senior Analyst"):
        critical_roles = [r for r in role_assignments if r["sensitivity"] == "critical"]
        if critical_roles:
            names_str = ", ".join(r["role_name"] for r in critical_roles)
            risk_flags.append(
                f"OVER-PRIVILEGED — {title} holds critical-sensitivity role(s): {names_str}"
            )

    after_hours = log_summary.get("after_hours_count", 0)
    if after_hours >= 3:
        risk_flags.append(
            f"AFTER-HOURS ACCESS — {after_hours} login(s) detected between 11pm and 5am"
        )

    if risk_flags:
        lines.append("")
        lines.append("RISK FLAGS:")
        for flag in risk_flags:
            lines.append(f"  - {flag}")

    # ---- Roles block ----
    lines.append("")
    lines.append(f"ASSIGNED ROLES ({len(role_assignments)} total):")

    if not role_assignments:
        lines.append("  No roles assigned.")
    else:
        # Group by system for readability
        by_system = defaultdict(list)
        for r in role_assignments:
            by_system[r["system"]].append(r)

        for system, sys_roles in sorted(by_system.items()):
            lines.append(f"  System: {system}")
            for r in sys_roles:
                dormant_flag = " [DORMANT — unused 90+ days]" if r["is_dormant"] else ""
                anomaly_flag = f" [ANOMALY: {r['anomaly_type']}]" if r["is_anomaly"] and r["anomaly_type"] else ""
                lines.append(
                    f"    - {r['role_name']} (sensitivity: {r['sensitivity']})"
                    f" | granted: {r['granted_date']} | last used: {r['last_used_date']}"
                    f"{dormant_flag}{anomaly_flag}"
                )
                if r["sod_conflicts"]:
                    conflicts_str = ", ".join(r["sod_conflicts"])
                    lines.append(f"      SoD conflicts with: {conflicts_str}")

    # ---- Access activity block ----
    lines.append("")
    lines.append("ACCESS ACTIVITY SUMMARY:")

    if not log_summary:
        lines.append("  No access log data found.")
    else:
        systems_str = ", ".join(log_summary.get("systems_accessed", []))
        action_bd = log_summary.get("action_breakdown", {})
        action_str = " | ".join(f"{k}: {v}" for k, v in sorted(action_bd.items()))

        lines.append(f"  Total actions logged  : {log_summary.get('total_actions', 0)}")
        lines.append(f"  Systems accessed      : {systems_str or 'none'}")
        lines.append(f"  Last login            : {log_summary.get('last_login', 'never')}")
        lines.append(f"  Days since last login : {log_summary.get('days_since_login', 'N/A')}")
        lines.append(f"  Action breakdown      : {action_str or 'none'}")
        lines.append(f"  Denied attempts       : {log_summary.get('denied_count', 0)}")
        lines.append(f"  After-hours logins    : {log_summary.get('after_hours_count', 0)}")

    return "\n".join(lines)

# ---------------------------------------------------------------------------
# BUILD METADATA PAYLOAD (for Qdrant filtered search)
# ---------------------------------------------------------------------------

def build_metadata(
    user: pd.Series,
    role_assignments: list,
    log_summary: dict,
    sod_violations: list,
) -> dict:
    """
    Structured payload stored alongside the vector in Qdrant.
    Allows fast filtered queries without touching the LLM:
      - filter by department
      - filter by status (terminated, active)
      - filter by sensitivity level
      - filter by anomaly type
    """
    uid = user["user_id"]
    status = user["status"]

    role_names     = [r["role_name"] for r in role_assignments]
    systems        = list({r["system"] for r in role_assignments})
    sensitivities  = list({r["sensitivity"] for r in role_assignments})
    anomaly_types  = list({r["anomaly_type"] for r in role_assignments if r.get("anomaly_type")})

    # Merge log-detected anomalies
    for at in log_summary.get("log_anomaly_types", []):
        if at and at not in anomaly_types:
            anomaly_types.append(at)

    # Add rule-based anomaly types
    if status == "terminated" and role_assignments:
        if "orphaned_account" not in anomaly_types:
            anomaly_types.append("orphaned_account")
    if sod_violations:
        if "sod_violation" not in anomaly_types:
            anomaly_types.append("sod_violation")
    if any(r["is_dormant"] for r in role_assignments):
        if "dormant_access" not in anomaly_types:
            anomaly_types.append("dormant_access")
    if user["job_title"] in ("Analyst", "Senior Analyst"):
        if any(r["sensitivity"] == "critical" for r in role_assignments):
            if "over_privileged" not in anomaly_types:
                anomaly_types.append("over_privileged")
    if log_summary.get("after_hours_count", 0) >= 3:
        if "after_hours_access" not in anomaly_types:
            anomaly_types.append("after_hours_access")

    hire_dt = user["hire_date"]
    term_dt = user.get("termination_date")

    return {
        "user_id":            uid,
        "name":               user["name"],
        "email":              user.get("email", ""),
        "department":         user["department"],
        "job_title":          user["job_title"],
        "status":             status,
        "location":           user.get("location", ""),
        "hire_date":          hire_dt.strftime("%Y-%m-%d") if pd.notna(hire_dt) else None,
        "termination_date":   term_dt.strftime("%Y-%m-%d") if pd.notna(term_dt) else None,
        "manager_id":         str(user.get("manager_id", "") or ""),
        "role_names":         role_names,
        "systems_with_access":systems,
        "sensitivity_levels": sensitivities,
        "has_critical_access":("critical" in sensitivities),
        "has_high_access":    ("high" in sensitivities or "critical" in sensitivities),
        "role_count":         len(role_assignments),
        "has_sod_violation":  len(sod_violations) > 0,
        "sod_violation_pairs":[[v["role_a"], v["role_b"]] for v in sod_violations],
        "has_dormant_access": any(r["is_dormant"] for r in role_assignments),
        "dormant_role_count": sum(1 for r in role_assignments if r["is_dormant"]),
        "is_orphaned":        (status == "terminated" and len(role_assignments) > 0),
        "after_hours_count":  log_summary.get("after_hours_count", 0),
        "days_since_login":   log_summary.get("days_since_login", 9999),
        "total_actions":      log_summary.get("total_actions", 0),
        "denied_count":       log_summary.get("denied_count", 0),
        "anomaly_types":      anomaly_types,
        "is_anomalous":       len(anomaly_types) > 0,
    }

# ---------------------------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------------------------

def run_normaliser():
    print("\n=== Normaliser — Building User-Centric Chunks ===\n")

    # 1. Load
    users, roles, user_roles, logs = load_raw_data()

    # 2. Build lookup tables
    role_lookup = build_role_lookup(roles)
    log_summaries = build_log_summaries(logs)
    user_role_details = build_user_role_details(user_roles, role_lookup)

    # 3. Process each user
    print("  Building chunks for each user...")
    chunks = []
    metadata_store = []
    anomaly_counts = defaultdict(int)

    for _, user in users.iterrows():
        uid = str(user["user_id"])
        role_assignments = user_role_details.get(uid, [])
        log_summary = log_summaries.get(uid, {})
        sod_violations = detect_sod_violations(role_assignments)

        chunk_text = build_user_chunk(user, role_assignments, log_summary, sod_violations)
        metadata = build_metadata(user, role_assignments, log_summary, sod_violations)

        chunks.append({
            "chunk_id":  f"chunk_{uid}",
            "user_id":   uid,
            "text":      chunk_text,
            "metadata":  metadata,
        })
        metadata_store.append(metadata)

        for at in metadata["anomaly_types"]:
            anomaly_counts[at] += 1

    # 4. Save outputs
    chunks_path   = os.path.join(PROCESSED_DIR, "user_chunks.json")
    metadata_path = os.path.join(PROCESSED_DIR, "metadata_store.json")

    with open(chunks_path, "w") as f:
        json.dump(chunks, f, indent=2)

    with open(metadata_path, "w") as f:
        json.dump(metadata_store, f, indent=2)

    # 5. Print summary
    total_anomalous = sum(1 for m in metadata_store if m["is_anomalous"])
    avg_chunk_len = sum(len(c["text"]) for c in chunks) // len(chunks)

    print(f"\n=== Normalisation Complete ===\n")
    print(f"  Total user chunks        : {len(chunks)}")
    print(f"  Anomalous users          : {total_anomalous}")
    print(f"  Clean users              : {len(chunks) - total_anomalous}")
    print(f"  Avg chunk length (chars) : {avg_chunk_len}")
    print(f"\n  Anomaly type breakdown:")
    for at, count in sorted(anomaly_counts.items()):
        print(f"    {at:<30} : {count} users")

    print(f"\n  Output files:")
    print(f"    {chunks_path}")
    print(f"    {metadata_path}")

    # 6. Print a sample chunk so you can verify it looks right
    sample = next((c for c in chunks if c["metadata"]["is_anomalous"]), chunks[0])
    print(f"\n--- Sample chunk (anomalous user: {sample['user_id']}) ---\n")
    print(sample["text"])
    print("\n--- End sample ---\n")

    return chunks, metadata_store


if __name__ == "__main__":
    run_normaliser()