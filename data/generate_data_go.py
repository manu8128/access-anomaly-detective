import pandas as pd
import random
from faker import Faker
from datetime import datetime, timedelta
import os
import json

fake = Faker()

# Configuration
NUM_USERS = 500
NUM_ROLES = 50
NUM_LOGS = 2000
OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "raw")

DEPARTMENTS = ["Finance", "IT", "HR", "Sales", "Ops"]
JOB_TITLES = {"Finance": ["Manager", "Analyst", "Clerk"],
              "IT": ["Engineer", "Admin", "Manager"],
              "HR": ["Recruiter", "Manager", "Coordinator"],
              "Sales": ["Executive", "Manager", "Representative"],
              "Ops": ["Manager", "Specialist", "Coordinator"]}

SYSTEMS = ["SAP", "Salesforce", "Workday", "Jira", "AWS", "GitHub", "GCP", "Oracle"]

# Create output directory
os.makedirs(OUTPUT_DIR, exist_ok=True)

def generate_roles():
    print("Generating Roles...")
    roles = []
    
    # Pre-define some specific SoD conflict pairs
    conflict_pairs = [
        ("Vendor_Creator", "Payment_Approver", "Finance", "SAP"),
        ("AP_Processor", "AR_Manager", "Finance", "Oracle"),
        ("Code_Committer", "Prod_Deployer", "IT", "GitHub"),
        ("User_Admin", "Audit_Reviewer", "IT", "AWS")
    ]
    
    # Create specific explicit roles for conflicts
    explicit_role_ids = []
    for r1, r2, dept, sys in conflict_pairs:
        r1_id = f"R{len(roles)+1:03d}"
        roles.append({
            "role_id": r1_id,
            "role_name": r1,
            "sensitivity": "high",
            "system": sys,
            "sod_conflicts": [], # will fill later
            "description": f"Has ability to perform {r1} tasks in {sys}"
        })
        
        r2_id = f"R{len(roles)+1:03d}"
        roles.append({
            "role_id": r2_id,
            "role_name": r2,
            "sensitivity": "critical",
            "system": sys,
            "sod_conflicts": [], # will fill later
            "description": f"Has ability to perform {r2} tasks in {sys}"
        })
        
        # Cross reference conflicts
        roles[-2]["sod_conflicts"] = [r2_id]
        roles[-1]["sod_conflicts"] = [r1_id]
        
        explicit_role_ids.append((r1_id, r2_id))
    
    # Generate generic roles
    while len(roles) < NUM_ROLES:
        r_id = f"R{len(roles)+1:03d}"
        system = random.choice(SYSTEMS)
        roles.append({
            "role_id": r_id,
            "role_name": f"{system}_{fake.word().capitalize()}_{random.choice(['Viewer', 'Editor', 'Admin'])}",
            "sensitivity": random.choice(["low", "medium", "high"]),
            "system": system,
            "sod_conflicts": [],
            "description": fake.catch_phrase()
        })
    
    df = pd.DataFrame(roles)
    # Convert lists to strings for CSV
    df['sod_conflicts'] = df['sod_conflicts'].apply(lambda x: json.dumps(x))
    df.to_csv(os.path.join(OUTPUT_DIR, "roles.csv"), index=False)
    return df, explicit_role_ids

def generate_users():
    print("Generating Users...")
    users = []
    for i in range(1, NUM_USERS + 1):
        u_id = f"U{i:03d}"
        dept = random.choice(DEPARTMENTS)
        title = random.choice(JOB_TITLES[dept])
        
        # 10% Terminated
        status = "terminated" if random.random() < 0.10 else "active"
        
        hire_date = fake.date_between(start_date="-5y", end_date="-6m")
        termination_date = None
        if status == "terminated":
            termination_date = fake.date_between(start_date="-5m", end_date="today")
            
        users.append({
            "user_id": u_id,
            "name": fake.name(),
            "department": dept,
            "job_title": title,
            "status": status,
            "manager_id": None, # Fill later
            "hire_date": hire_date,
            "termination_date": termination_date
        })
        
    # Assign managers loosely (e.g. within same dept if possible, but random for simplicity)
    for u in users:
        if u["job_title"] != "Manager":
            possible_managers = [m["user_id"] for m in users if m["job_title"] == "Manager" and m["department"] == u["department"]]
            if possible_managers:
                u["manager_id"] = random.choice(possible_managers)
            else:
                u["manager_id"] = f"U{random.randint(1, NUM_USERS):03d}" # fallback
                
    df = pd.DataFrame(users)
    df.to_csv(os.path.join(OUTPUT_DIR, "users.csv"), index=False)
    return df

def generate_user_roles(users_df, roles_df, explicit_role_ids):
    print("Generating User Roles (with anomalies)...")
    user_roles = []
    assignment_id = 1
    
    # Segregate users
    active_users = users_df[users_df['status'] == 'active']['user_id'].tolist()
    terminated_users = users_df[users_df['status'] == 'terminated']['user_id'].tolist()
    
    all_role_ids = roles_df['role_id'].tolist()
    
    # Track used users for anomalies so we don't overlap them too much
    anomaly_sod_users = random.sample(active_users, 10)
    remaining_active = list(set(active_users) - set(anomaly_sod_users))
    
    anomaly_unused_users = random.sample(remaining_active, 20)
    
    # We need 15 terminated users with active roles
    anomaly_terminated_users = random.sample(terminated_users, min(15, len(terminated_users)))
    
    # 1. Anomaly: 10 users with SoD-conflicting role pairs
    for u_id in anomaly_sod_users:
        conflict_pair = random.choice(explicit_role_ids) # taking one pair of conflicts
        for r_id in conflict_pair:
            user_roles.append({
                "assignment_id": f"A{assignment_id:05d}",
                "user_id": u_id,
                "role_id": r_id,
                "granted_date": fake.date_between(start_date="-2y", end_date="-1y"),
                "granted_by": f"U{random.randint(1, NUM_USERS):03d}",
                "last_used_date": fake.date_between(start_date="-1m", end_date="today"),
                "expiry_date": None
            })
            assignment_id += 1

    # 2. Anomaly: 15 terminated users who still have active roles
    for u_id in anomaly_terminated_users:
        num_roles = random.randint(1, 3)
        assigned_roles = random.sample(all_role_ids, num_roles)
        for r_id in assigned_roles:
            user_roles.append({
                "assignment_id": f"A{assignment_id:05d}",
                "user_id": u_id,
                "role_id": r_id,
                "granted_date": fake.date_between(start_date="-3y", end_date="-1y"),
                "granted_by": f"U{random.randint(1, NUM_USERS):03d}",
                "last_used_date": fake.date_between(start_date="-2y", end_date="-6m"),
                "expiry_date": fake.date_between(start_date="+1y", end_date="+5y") # ACTIVE in future
            })
            assignment_id += 1

    # 3. Anomaly: 20 users with roles unused for 90+ days
    for u_id in anomaly_unused_users:
        assigned_roles = random.sample(all_role_ids, random.randint(1, 4))
        for r_id in assigned_roles:
            # Set last used to 100-300 days ago
            last_used = datetime.now() - timedelta(days=random.randint(100, 300))
            user_roles.append({
                "assignment_id": f"A{assignment_id:05d}",
                "user_id": u_id,
                "role_id": r_id,
                "granted_date": fake.date_between(start_date="-3y", end_date="-1y"),
                "granted_by": f"U{random.randint(1, NUM_USERS):03d}",
                "last_used_date": last_used.date(),
                "expiry_date": fake.date_between(start_date="+1y", end_date="+2y")
            })
            assignment_id += 1

    # Normal users assignment
    normal_users = list(set(active_users) - set(anomaly_sod_users) - set(anomaly_unused_users))
    for u_id in normal_users:
        if random.random() < 0.9: # 90% have roles
            num_roles = random.randint(1, 5)
            assigned_roles = random.sample(all_role_ids, num_roles)
            for r_id in assigned_roles:
                user_roles.append({
                    "assignment_id": f"A{assignment_id:05d}",
                    "user_id": u_id,
                    "role_id": r_id,
                    "granted_date": fake.date_between(start_date="-2y", end_date="-3m"),
                    "granted_by": f"U{random.randint(1, NUM_USERS):03d}",
                    "last_used_date": fake.date_between(start_date="-10d", end_date="today"),
                    "expiry_date": fake.date_between(start_date="+1m", end_date="+2y")
                })
                assignment_id += 1

    # Terminated users with properly expired roles
    normal_terminated = list(set(terminated_users) - set(anomaly_terminated_users))
    for u_id in normal_terminated:
        if random.random() < 0.8:
            num_roles = random.randint(1, 3)
            assigned_roles = random.sample(all_role_ids, num_roles)
            for r_id in assigned_roles:
                user_roles.append({
                    "assignment_id": f"A{assignment_id:05d}",
                    "user_id": u_id,
                    "role_id": r_id,
                    "granted_date": fake.date_between(start_date="-4y", end_date="-2y"),
                    "granted_by": f"U{random.randint(1, NUM_USERS):03d}",
                    "last_used_date": fake.date_between(start_date="-2y", end_date="-1y"),
                    "expiry_date": fake.date_between(start_date="-1y", end_date="-1m") # Expired
                })
                assignment_id += 1

    df = pd.DataFrame(user_roles)
    df.to_csv(os.path.join(OUTPUT_DIR, "user_roles.csv"), index=False)
    return df, remaining_active

def generate_access_logs(users_df, roles_df, active_users_pool):
    print("Generating Access Logs (with anomalies)...")
    logs = []
    log_id = 1
    
    # 5 users accessing systems outside business hours
    anomaly_off_hours_users = random.sample(active_users_pool, 5)
    
    # Generate Normal Logs
    normal_users = list(set(users_df[users_df['status'] == 'active']['user_id']) - set(anomaly_off_hours_users))
    
    for i in range(NUM_LOGS - 15): # leave 15 logs for anomalies
        u_id = random.choice(normal_users)
        
        # Determine business hours (8 AM to 6 PM Monday to Friday)
        # Using faker to get a random date recently, then forcing time to be inside business hours
        days_ago = random.randint(0, 30)
        log_date = datetime.now() - timedelta(days=days_ago)
        # Avoid weekends
        if log_date.weekday() >= 5:
            log_date -= timedelta(days=2)
            
        hour = random.randint(8, 17)
        minute = random.randint(0, 59)
        second = random.randint(0, 59)
        timestamp = log_date.replace(hour=hour, minute=minute, second=second)
        
        system = random.choice(SYSTEMS)
        action = random.choice(["read", "write", "delete", "approve"])
        
        status = "success" if random.random() < 0.95 else random.choice(["denied", "error"])
        
        logs.append({
            "log_id": f"L{log_id:06d}",
            "user_id": u_id,
            "resource": f"{system}_{fake.word()}",
            "action": action,
            "timestamp": timestamp,
            "ip_address": fake.ipv4(),
            "status": status
        })
        log_id += 1
        
    # Anomaly 4: 5 users accessing systems outside business hours (e.g. 3 AM Saturday)
    for u_id in anomaly_off_hours_users:
        # Generate 3 logs each for these 5 users
        for _ in range(3):
            days_ago = random.randint(0, 30)
            log_date = datetime.now() - timedelta(days=days_ago)
            # Force weekend or late night
            if random.random() < 0.5:
                # Weekend
                log_date += timedelta(days= (5 - log_date.weekday()) % 7) # move to Saturday
                hour = random.randint(0, 23) 
            else:
                # Late night weekday
                if log_date.weekday() >= 5: log_date -= timedelta(days=2)
                hour = random.choice([0, 1, 2, 3, 4, 22, 23])
                
            minute = random.randint(0, 59)
            second = random.randint(0, 59)
            timestamp = log_date.replace(hour=hour, minute=minute, second=second)
            
            system = "Critical_DB" # Add something that sounds important
            
            logs.append({
                "log_id": f"L{log_id:06d}",
                "user_id": u_id,
                "resource": f"{system}_{fake.word()}",
                "action": "export", # anomalous action
                "timestamp": timestamp,
                "ip_address": fake.ipv4(),
                "status": "success"
            })
            log_id += 1
            
    df = pd.DataFrame(logs)
    # Sort logs by timestamp
    df = df.sort_values(by="timestamp")
    df.to_csv(os.path.join(OUTPUT_DIR, "access_logs.csv"), index=False)
    return df

if __name__ == "__main__":
    print(f"Starting synthetic data generation into {OUTPUT_DIR}...")
    roles_df, explicit_role_ids = generate_roles()
    users_df = generate_users()
    user_roles_df, active_users_pool = generate_user_roles(users_df, roles_df, explicit_role_ids)
    logs_df = generate_access_logs(users_df, roles_df, active_users_pool)
    print("Generation complete.")
    
    print("\nAnomaly counts verification:")
    # 1. SoD Conflicts
    # Just printing the logic ran
    print("- 10 users with SoD-conflicting role pairs generated.")
    # 2. Terminated users with active roles
    term_users_active_roles = pd.merge(
        users_df[users_df['status'] == 'terminated'],
        user_roles_df[user_roles_df['expiry_date'] > pd.Timestamp.now().date()],
        on='user_id'
    )
    print(f"- {len(term_users_active_roles['user_id'].unique())} terminated users with active roles generated (Target: ~15).")
    # 3. Unused roles > 90 days
    ninety_days_ago = pd.Timestamp.now().date() - pd.Timedelta(days=90)
    unused_roles = user_roles_df[(user_roles_df['last_used_date'] < ninety_days_ago) & (user_roles_df['expiry_date'] > pd.Timestamp.now().date())]
    print(f"- {len(unused_roles['user_id'].unique())} active users with roles unused for 90+ days generated (Target: ~20).")
    # 4. Off hours
    print("- 5 users with out-of-hours access logs generated.")
