"""
generate_data.py
----------------
Synthetic data generator for the Access Anomaly Detective project.

Generates four CSV files that simulate a real enterprise IGA dataset:
  - users.csv          : 500 employees across departments
  - roles.csv          : 50 roles across enterprise systems
  - user_roles.csv     : role assignments (who has what)
  - access_logs.csv    : 5000 access activity log entries

Deliberately injects 5 anomaly types with known ground truth,
so you can build a proper RAGAS evaluation dataset afterwards.

Anomaly types injected:
  1. SoD violations       — users holding conflicting role pairs (e.g. AP + AR)
  2. Orphaned accounts    — terminated users who still have active role assignments
  3. Dormant access       — active users with roles unused for 90+ days
  4. Over-privileged      — users with high-sensitivity roles beyond their job level
  5. After-hours access   — logins occurring between 11pm and 5am

Usage:
    pip install faker pandas
    python generate_data.py

Output: ./data/raw/ directory with all four CSV files + anomaly_ground_truth.json
"""

import os
import json
import random
import pandas as pd
from datetime import datetime, timedelta
from faker import Faker

fake = Faker("en_IN")  # Indian locale for names — fits the Bengaluru context
random.seed(42)
Faker.seed(42)

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "raw")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------------------------

DEPARTMENTS = ["Finance", "IT", "HR", "Sales", "Operations", "Legal", "Procurement"]

JOB_LEVELS = {
    "Analyst":        {"sensitivity_ceiling": "medium", "weight": 35},
    "Senior Analyst": {"sensitivity_ceiling": "medium", "weight": 20},
    "Manager":        {"sensitivity_ceiling": "high",   "weight": 20},
    "Senior Manager": {"sensitivity_ceiling": "high",   "weight": 10},
    "Director":       {"sensitivity_ceiling": "critical","weight": 8},
    "VP":             {"sensitivity_ceiling": "critical","weight": 4},
    "C-Suite":        {"sensitivity_ceiling": "critical","weight": 3},
}

SYSTEMS = ["SAP", "Salesforce", "Workday", "Oracle", "ServiceNow", "GitHub", "AWS", "Jira"]

# SoD conflict pairs — role names that should never coexist on one user.
# Format: (role_name_A, role_name_B, reason)
SOD_CONFLICT_PAIRS = [
    ("AP_Processor",     "AP_Approver",       "Cannot process and approve the same AP transaction"),
    ("AR_Processor",     "AR_Approver",       "Cannot process and approve the same AR transaction"),
    ("AP_Processor",     "AR_Processor",      "Full access to both payables and receivables is a fraud risk"),
    ("Payroll_Preparer", "Payroll_Approver",  "Cannot prepare and approve own payroll"),
    ("PO_Creator",       "PO_Approver",       "Cannot create and approve own purchase orders"),
    ("User_Provisioner", "Access_Reviewer",   "Cannot provision and certify own access grants"),
    ("IT_Admin",         "Audit_Log_Manager", "Admin who controls audit logs can cover their tracks"),
]

ROLE_DEFINITIONS = [
    # Finance — Accounts Payable
    {"role_name": "AP_Processor",      "system": "SAP",        "sensitivity": "high",     "department_hint": "Finance"},
    {"role_name": "AP_Approver",       "system": "SAP",        "sensitivity": "critical", "department_hint": "Finance"},
    {"role_name": "AP_Viewer",         "system": "SAP",        "sensitivity": "low",      "department_hint": "Finance"},
    # Finance — Accounts Receivable
    {"role_name": "AR_Processor",      "system": "SAP",        "sensitivity": "high",     "department_hint": "Finance"},
    {"role_name": "AR_Approver",       "system": "SAP",        "sensitivity": "critical", "department_hint": "Finance"},
    {"role_name": "AR_Viewer",         "system": "SAP",        "sensitivity": "low",      "department_hint": "Finance"},
    # Finance — Payroll
    {"role_name": "Payroll_Preparer",  "system": "Workday",    "sensitivity": "critical", "department_hint": "HR"},
    {"role_name": "Payroll_Approver",  "system": "Workday",    "sensitivity": "critical", "department_hint": "HR"},
    {"role_name": "Payroll_Viewer",    "system": "Workday",    "sensitivity": "high",     "department_hint": "HR"},
    # Procurement
    {"role_name": "PO_Creator",        "system": "SAP",        "sensitivity": "medium",   "department_hint": "Procurement"},
    {"role_name": "PO_Approver",       "system": "SAP",        "sensitivity": "high",     "department_hint": "Procurement"},
    {"role_name": "PO_Viewer",         "system": "SAP",        "sensitivity": "low",      "department_hint": "Procurement"},
    # IT & Security
    {"role_name": "IT_Admin",          "system": "AWS",        "sensitivity": "critical", "department_hint": "IT"},
    {"role_name": "IT_Support",        "system": "ServiceNow", "sensitivity": "medium",   "department_hint": "IT"},
    {"role_name": "User_Provisioner",  "system": "Workday",    "sensitivity": "high",     "department_hint": "IT"},
    {"role_name": "Access_Reviewer",   "system": "Workday",    "sensitivity": "high",     "department_hint": "IT"},
    {"role_name": "Audit_Log_Manager", "system": "AWS",        "sensitivity": "critical", "department_hint": "IT"},
    {"role_name": "Security_Analyst",  "system": "AWS",        "sensitivity": "high",     "department_hint": "IT"},
    # HR
    {"role_name": "HR_Manager",        "system": "Workday",    "sensitivity": "high",     "department_hint": "HR"},
    {"role_name": "HR_Viewer",         "system": "Workday",    "sensitivity": "medium",   "department_hint": "HR"},
    {"role_name": "Recruiter",         "system": "Workday",    "sensitivity": "low",      "department_hint": "HR"},
    # Sales
    {"role_name": "CRM_Admin",         "system": "Salesforce", "sensitivity": "high",     "department_hint": "Sales"},
    {"role_name": "CRM_Manager",       "system": "Salesforce", "sensitivity": "medium",   "department_hint": "Sales"},
    {"role_name": "CRM_User",          "system": "Salesforce", "sensitivity": "low",      "department_hint": "Sales"},
    {"role_name": "Sales_Reporting",   "system": "Salesforce", "sensitivity": "low",      "department_hint": "Sales"},
    # Engineering / Dev
    {"role_name": "GitHub_Admin",      "system": "GitHub",     "sensitivity": "high",     "department_hint": "IT"},
    {"role_name": "GitHub_Developer",  "system": "GitHub",     "sensitivity": "medium",   "department_hint": "IT"},
    {"role_name": "GitHub_Viewer",     "system": "GitHub",     "sensitivity": "low",      "department_hint": "IT"},
    {"role_name": "AWS_Admin",         "system": "AWS",        "sensitivity": "critical", "department_hint": "IT"},
    {"role_name": "AWS_Developer",     "system": "AWS",        "sensitivity": "high",     "department_hint": "IT"},
    {"role_name": "AWS_ReadOnly",      "system": "AWS",        "sensitivity": "low",      "department_hint": "IT"},
    # Operations
    {"role_name": "Ops_Manager",       "system": "ServiceNow", "sensitivity": "medium",   "department_hint": "Operations"},
    {"role_name": "Ops_Analyst",       "system": "ServiceNow", "sensitivity": "low",      "department_hint": "Operations"},
    {"role_name": "Incident_Manager",  "system": "ServiceNow", "sensitivity": "medium",   "department_hint": "Operations"},
    {"role_name": "Change_Manager",    "system": "ServiceNow", "sensitivity": "high",     "department_hint": "Operations"},
    # Legal & Compliance
    {"role_name": "Legal_Counsel",     "system": "Oracle",     "sensitivity": "high",     "department_hint": "Legal"},
    {"role_name": "Compliance_Officer","system": "Oracle",     "sensitivity": "high",     "department_hint": "Legal"},
    {"role_name": "Contract_Viewer",   "system": "Oracle",     "sensitivity": "medium",   "department_hint": "Legal"},
    # Reporting / BI
    {"role_name": "Finance_Reporter",  "system": "SAP",        "sensitivity": "medium",   "department_hint": "Finance"},
    {"role_name": "HR_Reporter",       "system": "Workday",    "sensitivity": "medium",   "department_hint": "HR"},
    {"role_name": "Sales_Reporter",    "system": "Salesforce", "sensitivity": "low",      "department_hint": "Sales"},
    {"role_name": "Ops_Reporter",      "system": "ServiceNow", "sensitivity": "low",      "department_hint": "Operations"},
    # Generic cross-system
    {"role_name": "Jira_Admin",        "system": "Jira",       "sensitivity": "medium",   "department_hint": "IT"},
    {"role_name": "Jira_User",         "system": "Jira",       "sensitivity": "low",      "department_hint": "IT"},
    {"role_name": "ServiceNow_Admin",  "system": "ServiceNow", "sensitivity": "high",     "department_hint": "IT"},
    {"role_name": "Read_Only_All",     "system": "Oracle",     "sensitivity": "low",      "department_hint": None},
    {"role_name": "Report_Consumer",   "system": "Oracle",     "sensitivity": "low",      "department_hint": None},
    {"role_name": "VPN_User",          "system": "AWS",        "sensitivity": "low",      "department_hint": None},
    {"role_name": "MFA_Admin",         "system": "AWS",        "sensitivity": "critical", "department_hint": "IT"},
    {"role_name": "Data_Steward",      "system": "Oracle",     "sensitivity": "high",     "department_hint": "Legal"},
]

SENSITIVITY_ORDER = {"low": 0, "medium": 1, "high": 2, "critical": 3}

# ---------------------------------------------------------------------------
# HELPER UTILITIES
# ---------------------------------------------------------------------------

def random_date(start: datetime, end: datetime) -> datetime:
    if start >= end:
        return start
    return start + timedelta(seconds=random.randint(0, int((end - start).total_seconds())))

def weighted_choice(options: list, weights: list):
    return random.choices(options, weights=weights, k=1)[0]

def job_level_list():
    levels = list(JOB_LEVELS.keys())
    weights = [JOB_LEVELS[l]["weight"] for l in levels]
    return levels, weights

# ---------------------------------------------------------------------------
# STEP 1: GENERATE ROLES
# ---------------------------------------------------------------------------

def generate_roles() -> pd.DataFrame:
    print("  Generating roles...")
    rows = []
    role_name_to_id = {}

    for i, r in enumerate(ROLE_DEFINITIONS):
        role_id = f"R{str(i+1).zfill(3)}"
        role_name_to_id[r["role_name"]] = role_id
        rows.append({
            "role_id":          role_id,
            "role_name":        r["role_name"],
            "system":           r["system"],
            "sensitivity":      r["sensitivity"],
            "department_hint":  r["department_hint"] or "Any",
            "description":      f"Grants {r['sensitivity']}-sensitivity access to {r['system']} for {r['role_name'].replace('_', ' ').lower()} functions.",
            "sod_conflicts":    "",  # filled below
        })

    df = pd.DataFrame(rows)

    # Populate SoD conflict role_ids
    conflict_map: dict[str, list[str]] = {r: [] for r in df["role_name"]}
    for a, b, _ in SOD_CONFLICT_PAIRS:
        if a in role_name_to_id and b in role_name_to_id:
            conflict_map[a].append(role_name_to_id[b])
            conflict_map[b].append(role_name_to_id[a])

    df["sod_conflicts"] = df["role_name"].apply(
        lambda n: "|".join(conflict_map[n]) if conflict_map[n] else ""
    )

    return df, role_name_to_id

# ---------------------------------------------------------------------------
# STEP 2: GENERATE USERS
# ---------------------------------------------------------------------------

def generate_users(n: int = 500) -> pd.DataFrame:
    print(f"  Generating {n} users...")
    now = datetime(2024, 12, 31)
    four_years_ago = now - timedelta(days=4 * 365)
    levels, weights = job_level_list()

    rows = []
    for i in range(1, n + 1):
        hire_date = random_date(four_years_ago, now - timedelta(days=30))

        # ~12% terminated
        is_terminated = random.random() < 0.12
        termination_date = None
        if is_terminated:
            # For terminated users, ensure hire_date was far enough in the past to actually terminate
            if (now - hire_date).days < 91:
                # push hire date back for these specific users
                hire_date = now - timedelta(days=random.randint(92, 4 * 365))
            
            termination_date = random_date(hire_date + timedelta(days=90), now)

        status = "terminated" if is_terminated else (
            "inactive" if random.random() < 0.05 else "active"
        )

        job_title = weighted_choice(levels, weights)
        department = random.choice(DEPARTMENTS)

        rows.append({
            "user_id":          f"U{str(i).zfill(4)}",
            "name":             fake.name(),
            "email":            fake.email(),
            "department":       department,
            "job_title":        job_title,
            "status":           status,
            "manager_id":       None,   # filled in second pass
            "hire_date":        hire_date.date().isoformat(),
            "termination_date": termination_date.date().isoformat() if termination_date else None,
            "location":         random.choice(["Bengaluru", "Mumbai", "Hyderabad", "Pune", "Delhi", "Chennai"]),
        })

    df = pd.DataFrame(rows)

    # Assign managers (managers/directors from same dept where possible)
    senior_ids = df[df["job_title"].isin(["Manager", "Senior Manager", "Director", "VP", "C-Suite"])]["user_id"].tolist()
    if not senior_ids:
        senior_ids = df["user_id"].tolist()

    def pick_manager(row):
        candidates = [uid for uid in senior_ids if uid != row["user_id"]]
        return random.choice(candidates) if candidates else None

    df["manager_id"] = df.apply(pick_manager, axis=1)

    return df

# ---------------------------------------------------------------------------
# STEP 3: GENERATE NORMAL ROLE ASSIGNMENTS
# ---------------------------------------------------------------------------

def generate_normal_assignments(
    users_df: pd.DataFrame,
    roles_df: pd.DataFrame,
    role_name_to_id: dict,
) -> tuple[pd.DataFrame, dict]:
    """
    Assigns roles to active/inactive users following realistic rules:
      - Role sensitivity must not exceed user's job level ceiling
      - Prefer roles matching user's department
      - Each user gets 1-4 roles
    """
    print("  Generating normal role assignments...")
    now = datetime(2024, 12, 31)

    sensitivity_ceiling = {u: JOB_LEVELS[jt]["sensitivity_ceiling"]
                           for u, jt in zip(users_df["user_id"], users_df["job_title"])}

    rows = []
    assignment_id = 1
    user_role_map: dict[str, list[str]] = {}  # user_id -> [role_id, ...]

    eligible_users = users_df[users_df["status"] != "terminated"]

    for _, user in eligible_users.iterrows():
        uid = user["user_id"]
        dept = user["department"]
        ceiling = sensitivity_ceiling[uid]
        ceiling_val = SENSITIVITY_ORDER[ceiling]

        # Filter eligible roles for this user
        eligible_roles = roles_df[
            roles_df["sensitivity"].apply(lambda s: SENSITIVITY_ORDER[s] <= ceiling_val)
        ]

        # Prefer department-matching roles (2:1 weight)
        dept_roles = eligible_roles[eligible_roles["department_hint"] == dept]
        other_roles = eligible_roles[eligible_roles["department_hint"] != dept]

        pool = pd.concat([dept_roles, dept_roles, other_roles]).drop_duplicates("role_id")

        if pool.empty:
            pool = eligible_roles

        n_roles = random.choices([1, 2, 3, 4], weights=[20, 40, 30, 10])[0]
        n_roles = min(n_roles, len(pool))
        assigned = pool.sample(n=n_roles, random_state=random.randint(0, 9999))

        hire_date = datetime.fromisoformat(user["hire_date"])
        assigned_ids = []

        for _, role in assigned.iterrows():
            granted_date = random_date(hire_date, now - timedelta(days=10))

            # last_used_date: most are recently used; ~15% haven't been used in 90+ days
            if random.random() < 0.15:
                last_used = random_date(hire_date, now - timedelta(days=90))
            else:
                last_used = random_date(now - timedelta(days=89), now)

            rows.append({
                "assignment_id":  f"A{str(assignment_id).zfill(5)}",
                "user_id":        uid,
                "role_id":        role["role_id"],
                "granted_date":   granted_date.date().isoformat(),
                "granted_by":     user["manager_id"],
                "last_used_date": last_used.date().isoformat(),
                "expiry_date":    None,
                "is_anomaly":     False,
                "anomaly_type":   None,
            })
            assigned_ids.append(role["role_id"])
            assignment_id += 1

        user_role_map[uid] = assigned_ids

    return pd.DataFrame(rows), user_role_map, assignment_id

# ---------------------------------------------------------------------------
# STEP 4: INJECT ANOMALIES
# ---------------------------------------------------------------------------

def inject_anomalies(
    users_df: pd.DataFrame,
    roles_df: pd.DataFrame,
    assignments_df: pd.DataFrame,
    user_role_map: dict,
    role_name_to_id: dict,
    next_id: int,
) -> tuple[pd.DataFrame, dict]:
    """
    Injects exactly 5 anomaly types. Returns updated assignments and
    a ground_truth dict mapping anomaly_type -> list of affected user_ids.
    """
    print("  Injecting anomalies...")
    now = datetime(2024, 12, 31)
    ground_truth = {}
    new_rows = []
    aid = next_id

    # ---- ANOMALY 1: SoD violations (10 users) ----------------------------
    # Pick 10 active users and assign both sides of a random SoD conflict pair
    sod_victims = users_df[users_df["status"] == "active"].sample(n=10, random_state=1)
    sod_user_ids = []

    for _, user in sod_victims.iterrows():
        uid = user["user_id"]
        pair = random.choice(SOD_CONFLICT_PAIRS)
        role_a, role_b = pair[0], pair[1]

        for rname in [role_a, role_b]:
            rid = role_name_to_id.get(rname)
            if rid is None:
                continue
            # Remove existing assignment for this role if any to avoid duplicates
            assignments_df = assignments_df[
                ~((assignments_df["user_id"] == uid) & (assignments_df["role_id"] == rid))
            ]
            granted = random_date(now - timedelta(days=180), now - timedelta(days=5))
            new_rows.append({
                "assignment_id":  f"A{str(aid).zfill(5)}",
                "user_id":        uid,
                "role_id":        rid,
                "granted_date":   granted.date().isoformat(),
                "granted_by":     user["manager_id"],
                "last_used_date": random_date(granted, now).date().isoformat(),
                "expiry_date":    None,
                "is_anomaly":     True,
                "anomaly_type":   "sod_violation",
            })
            aid += 1

        sod_user_ids.append(uid)

    ground_truth["sod_violation"] = sod_user_ids
    print(f"    SoD violations injected: {len(sod_user_ids)} users")

    # ---- ANOMALY 2: Orphaned accounts (15 terminated users with active roles) ----
    terminated = users_df[users_df["status"] == "terminated"].sample(n=15, random_state=2)
    orphan_user_ids = []

    for _, user in terminated.iterrows():
        uid = user["user_id"]
        term_date = datetime.fromisoformat(user["termination_date"])

        # Give them 1-3 roles that were never revoked after termination
        pool = roles_df[roles_df["sensitivity"].isin(["low", "medium", "high"])].sample(
            n=random.randint(1, 3), random_state=random.randint(0, 9999)
        )
        for _, role in pool.iterrows():
            granted = random_date(term_date - timedelta(days=365), term_date - timedelta(days=10))
            new_rows.append({
                "assignment_id":  f"A{str(aid).zfill(5)}",
                "user_id":        uid,
                "role_id":        role["role_id"],
                "granted_date":   granted.date().isoformat(),
                "granted_by":     user["manager_id"],
                "last_used_date": random_date(granted, term_date).date().isoformat(),
                "expiry_date":    None,     # <-- should have been revoked at termination
                "is_anomaly":     True,
                "anomaly_type":   "orphaned_account",
            })
            aid += 1

        orphan_user_ids.append(uid)

    ground_truth["orphaned_account"] = orphan_user_ids
    print(f"    Orphaned accounts injected: {len(orphan_user_ids)} users")

    # ---- ANOMALY 3: Dormant access (20 active users, roles unused 90+ days) ----
    active_users = users_df[users_df["status"] == "active"].sample(n=20, random_state=3)
    dormant_user_ids = []

    for _, user in active_users.iterrows():
        uid = user["user_id"]
        rid = roles_df.sample(n=1, random_state=random.randint(0, 9999)).iloc[0]["role_id"]

        granted = random_date(now - timedelta(days=730), now - timedelta(days=365))
        last_used = random_date(now - timedelta(days=365), now - timedelta(days=91))

        assignments_df = assignments_df[
            ~((assignments_df["user_id"] == uid) & (assignments_df["role_id"] == rid))
        ]
        new_rows.append({
            "assignment_id":  f"A{str(aid).zfill(5)}",
            "user_id":        uid,
            "role_id":        rid,
            "granted_date":   granted.date().isoformat(),
            "granted_by":     user["manager_id"],
            "last_used_date": last_used.date().isoformat(),   # > 90 days ago
            "expiry_date":    None,
            "is_anomaly":     True,
            "anomaly_type":   "dormant_access",
        })
        aid += 1
        dormant_user_ids.append(uid)

    ground_truth["dormant_access"] = dormant_user_ids
    print(f"    Dormant access injected: {len(dormant_user_ids)} users")

    # ---- ANOMALY 4: Over-privileged users (10 analysts with critical roles) ----
    analysts = users_df[
        (users_df["job_title"].isin(["Analyst", "Senior Analyst"])) &
        (users_df["status"] == "active")
    ].sample(n=10, random_state=4)

    critical_roles = roles_df[roles_df["sensitivity"] == "critical"]
    over_priv_user_ids = []

    for _, user in analysts.iterrows():
        uid = user["user_id"]
        role = critical_roles.sample(n=1, random_state=random.randint(0, 9999)).iloc[0]

        assignments_df = assignments_df[
            ~((assignments_df["user_id"] == uid) & (assignments_df["role_id"] == role["role_id"]))
        ]
        granted = random_date(now - timedelta(days=180), now - timedelta(days=7))
        new_rows.append({
            "assignment_id":  f"A{str(aid).zfill(5)}",
            "user_id":        uid,
            "role_id":        role["role_id"],
            "granted_date":   granted.date().isoformat(),
            "granted_by":     user["manager_id"],
            "last_used_date": random_date(granted, now).date().isoformat(),
            "expiry_date":    None,
            "is_anomaly":     True,
            "anomaly_type":   "over_privileged",
        })
        aid += 1
        over_priv_user_ids.append(uid)

    ground_truth["over_privileged"] = over_priv_user_ids
    print(f"    Over-privileged users injected: {len(over_priv_user_ids)} users")

    # ---- ANOMALY 5: After-hours access (flagged in access_logs, not here) ----
    # These users will be given an after_hours flag in the access log generator.
    after_hours_users = users_df[users_df["status"] == "active"].sample(n=5, random_state=5)
    ground_truth["after_hours_access"] = after_hours_users["user_id"].tolist()
    print(f"    After-hours users registered: {len(after_hours_users)} users (flagged in logs)")

    new_df = pd.DataFrame(new_rows) if new_rows else pd.DataFrame(columns=assignments_df.columns)
    combined = pd.concat([assignments_df, new_df], ignore_index=True)
    return combined, ground_truth

# ---------------------------------------------------------------------------
# STEP 5: GENERATE ACCESS LOGS
# ---------------------------------------------------------------------------

def generate_access_logs(
    users_df: pd.DataFrame,
    roles_df: pd.DataFrame,
    assignments_df: pd.DataFrame,
    after_hours_user_ids: list,
    n_logs: int = 5000,
) -> pd.DataFrame:
    print(f"  Generating {n_logs} access log entries...")
    now = datetime(2024, 12, 31)
    six_months_ago = now - timedelta(days=180)

    RESOURCES = {
        "SAP":         ["Invoice #INV-{}", "Payment Run #PR-{}", "Vendor Master", "GL Report", "Cost Center {}"],
        "Salesforce":  ["Opportunity #{}", "Account: Acme Corp", "Lead #{}", "Dashboard: Q4", "Contact: {}"],
        "Workday":     ["Employee #{}", "Payroll Run #{}", "Job Requisition #{}", "Benefits Enrollment", "Org Chart"],
        "Oracle":      ["Contract #{}", "Legal Document #{}", "Compliance Report", "Audit Trail", "Data Catalog"],
        "ServiceNow":  ["Incident INC{}", "Change CHG{}", "Problem PRB{}", "CMDB Entry #{}", "SLA Report"],
        "GitHub":      ["Repo: backend-api", "PR #{}", "Branch: main", "Secrets Manager", "Actions Pipeline"],
        "AWS":         ["S3 Bucket: prod-data", "EC2 Instance i-{}", "RDS Cluster", "IAM Console", "CloudTrail"],
        "Jira":        ["Sprint Board", "Epic: Q4 Features", "Ticket PROJ-{}", "Roadmap", "Backlog"],
    }

    ACTIONS = ["read", "write", "delete", "approve", "export", "login", "modify"]
    ACTION_WEIGHTS = [40, 25, 5, 10, 8, 10, 2]

    after_hours_set = set(after_hours_user_ids)
    rows = []

    # Build user -> assigned systems map for realistic log generation
    merged = assignments_df.merge(roles_df[["role_id", "system"]], on="role_id", how="left")
    user_systems: dict[str, list[str]] = {}
    for uid, grp in merged.groupby("user_id"):
        user_systems[uid] = grp["system"].dropna().unique().tolist()

    active_users = users_df[users_df["status"] == "active"]["user_id"].tolist()

    for _ in range(n_logs):
        uid = random.choice(active_users)
        systems = user_systems.get(uid, random.sample(SYSTEMS, 1))
        system = random.choice(systems) if systems else random.choice(SYSTEMS)

        # Timestamp — after-hours users get 30% of their logs between 23:00-05:00
        base_ts = random_date(six_months_ago, now)
        if uid in after_hours_set and random.random() < 0.30:
            after_hour = random.randint(23, 28) % 24   # 23,0,1,2,3,4
            base_ts = base_ts.replace(hour=after_hour, minute=random.randint(0, 59))

        resource_templates = RESOURCES.get(system, ["Resource #{}"])
        resource = random.choice(resource_templates).format(random.randint(1000, 9999))

        action = weighted_choice(ACTIONS, ACTION_WEIGHTS)

        # 5% denied, 3% error, rest success
        status = random.choices(
            ["success", "denied", "error"],
            weights=[92, 5, 3]
        )[0]

        rows.append({
            "log_id":       f"L{str(len(rows)+1).zfill(6)}",
            "user_id":      uid,
            "system":       system,
            "resource":     resource,
            "action":       action,
            "timestamp":    base_ts.isoformat(),
            "ip_address":   fake.ipv4_private(),
            "status":       status,
            "is_anomaly":   uid in after_hours_set and base_ts.hour in list(range(0, 5)) + [23],
            "anomaly_type": "after_hours_access" if (uid in after_hours_set and base_ts.hour in list(range(0, 5)) + [23]) else None,
        })

    return pd.DataFrame(rows)

# ---------------------------------------------------------------------------
# STEP 6: BUILD EVALUATION Q&A GROUND TRUTH
# ---------------------------------------------------------------------------

def build_eval_dataset(ground_truth: dict, users_df: pd.DataFrame) -> list[dict]:
    """
    Creates 20 evaluation Q&A pairs.
    Each entry has: question, expected_answer_contains (keywords), anomaly_type, difficulty.
    Used as input to RAGAS evaluation later.
    """
    uid_to_name = dict(zip(users_df["user_id"], users_df["name"]))

    sod_sample   = ground_truth["sod_violation"][:3]
    orphan_sample = ground_truth["orphaned_account"][:3]
    dormant_sample = ground_truth["dormant_access"][:3]
    overpriv_sample = ground_truth["over_privileged"][:3]
    afterhours_sample = ground_truth["after_hours_access"][:2]

    qa_pairs = [
        # SoD violations
        {"question": "Which users have both AP_Processor and AP_Approver roles assigned?",
         "expected_contains": [uid_to_name.get(u, u) for u in sod_sample[:2]],
         "anomaly_type": "sod_violation", "difficulty": "medium"},

        {"question": "List all Segregation of Duties violations in the system.",
         "expected_contains": ["AP_Processor", "AP_Approver", "Payroll"],
         "anomaly_type": "sod_violation", "difficulty": "hard"},

        {"question": "Who has both payables and receivables access which is a fraud risk?",
         "expected_contains": ["AP_Processor", "AR_Processor"],
         "anomaly_type": "sod_violation", "difficulty": "medium"},

        # Orphaned accounts
        {"question": "Are there any terminated employees who still have active role assignments?",
         "expected_contains": ["terminated", "active"],
         "anomaly_type": "orphaned_account", "difficulty": "easy"},

        {"question": "List users whose accounts should have been revoked after termination.",
         "expected_contains": [uid_to_name.get(u, u) for u in orphan_sample[:2]],
         "anomaly_type": "orphaned_account", "difficulty": "medium"},

        {"question": "Which terminated users still have access to SAP or Workday?",
         "expected_contains": ["terminated"],
         "anomaly_type": "orphaned_account", "difficulty": "medium"},

        # Dormant access
        {"question": "Show me all role assignments that haven't been used in over 90 days.",
         "expected_contains": ["90 days", "last used"],
         "anomaly_type": "dormant_access", "difficulty": "easy"},

        {"question": "Which active users have roles they have never used or used very rarely?",
         "expected_contains": [uid_to_name.get(u, u) for u in dormant_sample[:2]],
         "anomaly_type": "dormant_access", "difficulty": "medium"},

        {"question": "Identify dormant entitlements that are candidates for access revocation.",
         "expected_contains": ["dormant", "revocation", "unused"],
         "anomaly_type": "dormant_access", "difficulty": "hard"},

        # Over-privileged
        {"question": "Which analysts have critical-sensitivity roles that exceed their job level?",
         "expected_contains": ["Analyst", "critical"],
         "anomaly_type": "over_privileged", "difficulty": "medium"},

        {"question": "List users whose role sensitivity doesn't match their job title.",
         "expected_contains": [uid_to_name.get(u, u) for u in overpriv_sample[:2]],
         "anomaly_type": "over_privileged", "difficulty": "hard"},

        {"question": "Who has AWS Admin or IT Admin access but is not in the IT department?",
         "expected_contains": ["AWS_Admin", "IT_Admin"],
         "anomaly_type": "over_privileged", "difficulty": "medium"},

        # After-hours access
        {"question": "Are there any users logging in between 11pm and 5am?",
         "expected_contains": ["after hours", "11pm", "23:00"],
         "anomaly_type": "after_hours_access", "difficulty": "easy"},

        {"question": "Show me suspicious login activity outside of business hours.",
         "expected_contains": [uid_to_name.get(u, u) for u in afterhours_sample],
         "anomaly_type": "after_hours_access", "difficulty": "medium"},

        # Compliance / audit queries
        {"question": "Summarise all access violations found in the system for a Q4 audit report.",
         "expected_contains": ["SoD", "orphaned", "dormant", "over-privileged"],
         "anomaly_type": "all", "difficulty": "hard"},

        {"question": "How many users currently have critical-sensitivity role assignments?",
         "expected_contains": ["critical"],
         "anomaly_type": "general", "difficulty": "easy"},

        {"question": "Which systems have the most high and critical sensitivity roles?",
         "expected_contains": ["SAP", "AWS", "Workday"],
         "anomaly_type": "general", "difficulty": "medium"},

        {"question": "List all Finance department users and their current role assignments.",
         "expected_contains": ["Finance", "AP", "AR"],
         "anomaly_type": "general", "difficulty": "easy"},

        {"question": "Which users were granted new roles in the last 30 days?",
         "expected_contains": ["granted_date"],
         "anomaly_type": "general", "difficulty": "easy"},

        {"question": "Show me all role assignments for users in the IT department with access to AWS.",
         "expected_contains": ["IT", "AWS"],
         "anomaly_type": "general", "difficulty": "medium"},
    ]

    return qa_pairs

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------

def main():
    print("\n=== Access Anomaly Detective — Synthetic Data Generator ===\n")

    print("[1/6] Generating roles...")
    roles_df, role_name_to_id = generate_roles()

    print("[2/6] Generating users...")
    users_df = generate_users(n=500)

    print("[3/6] Generating normal role assignments...")
    assignments_df, user_role_map, next_id = generate_normal_assignments(
        users_df, roles_df, role_name_to_id
    )

    print("[4/6] Injecting anomalies...")
    assignments_df, ground_truth = inject_anomalies(
        users_df, roles_df, assignments_df, user_role_map, role_name_to_id, next_id
    )

    print("[5/6] Generating access logs...")
    logs_df = generate_access_logs(
        users_df, roles_df, assignments_df,
        after_hours_user_ids=ground_truth["after_hours_access"]
    )

    print("[6/6] Saving files...")
    roles_df.to_csv(os.path.join(OUTPUT_DIR, "roles.csv"), index=False)
    users_df.to_csv(os.path.join(OUTPUT_DIR, "users.csv"), index=False)
    assignments_df.to_csv(os.path.join(OUTPUT_DIR, "user_roles.csv"), index=False)
    logs_df.to_csv(os.path.join(OUTPUT_DIR, "access_logs.csv"), index=False)

    # Ground truth for RAGAS evaluation
    eval_dataset = build_eval_dataset(ground_truth, users_df)
    with open(os.path.join(OUTPUT_DIR, "anomaly_ground_truth.json"), "w") as f:
        json.dump(ground_truth, f, indent=2)
    with open(os.path.join(OUTPUT_DIR, "eval_dataset.json"), "w") as f:
        json.dump(eval_dataset, f, indent=2)

    # Summary
    print("\n=== Generation Complete ===\n")
    print(f"  roles.csv            : {len(roles_df)} roles")
    print(f"  users.csv            : {len(users_df)} users  "
          f"({len(users_df[users_df['status']=='active'])} active, "
          f"{len(users_df[users_df['status']=='terminated'])} terminated)")
    print(f"  user_roles.csv       : {len(assignments_df)} assignments  "
          f"({len(assignments_df[assignments_df['is_anomaly']==True])} anomalous)")
    print(f"  access_logs.csv      : {len(logs_df)} log entries  "
          f"({len(logs_df[logs_df['is_anomaly']==True])} flagged)")
    print(f"  anomaly_ground_truth : {sum(len(v) for v in ground_truth.values())} total anomalous user records")
    print(f"  eval_dataset.json    : {len(eval_dataset)} Q&A evaluation pairs")

    print("\n  Anomaly breakdown:")
    for k, v in ground_truth.items():
        print(f"    {k:<25} : {len(v)} users")

    print(f"\n  Output directory: {os.path.abspath(OUTPUT_DIR)}\n")

if __name__ == "__main__":
    main()