"""
Module: src/data_gen.py
Description: Vectorized relational database generator for transactional streams.
             Handles up to 500k rows efficiently without Faker performance traps.
"""

import sqlite3
import numpy as np
import pandas as pd
from faker import Faker

def generate_relational_data(num_users=10000, num_cards=15000, num_txns=500000, fraud_rate=0.001):
    print(f"[+] Initializing vectorized generation for {num_txns} transactions...")
    fake = Faker()
    np.random.seed(42)
    
    # 1. Generate Users
    user_ids = np.arange(10001, 10001 + num_users)
    start_date = pd.Timestamp("2025-01-01").to_julian_date()
    end_date = pd.Timestamp("2026-01-01").to_julian_date()
    
    signup_julian = np.random.uniform(start_date, end_date, size=num_users)
    signup_dates = pd.to_datetime(signup_julian, origin="julian", unit="D").strftime("%Y-%m-%d %H:%M:%S")
    credit_scores = np.random.randint(600, 850, size=num_users)
    account_statuses = np.random.choice(["Active", "Suspended"], size=num_users, p=[0.95, 0.05])
    
    df_users = pd.DataFrame({
        "user_id": user_ids,
        "signup_date": signup_dates,
        "credit_score": credit_scores,
        "account_status": account_statuses
    })

    # 2. Generate Cards
    card_ids = np.arange(500001, 500001 + num_cards)
    assigned_user_ids = np.random.choice(user_ids, size=num_cards)
    card_types = np.random.choice(["Gold", "Platinum", "Centurion"], size=num_cards, p=[0.5, 0.4, 0.1])
    
    # Credit limit tied logically to card type
    limit_map = {"Gold": 5000, "Platinum": 15000, "Centurion": 100000}
    credit_limits = np.array([limit_map[ct] for ct in card_types])
    
    df_cards = pd.DataFrame({
        "card_id": card_ids,
        "user_id": assigned_user_ids,
        "card_type": card_types,
        "credit_limit": credit_limits
    })

    # 3. Generate Transactions
    txn_ids = np.arange(10000001, 10000001 + num_txns)
    assigned_card_ids = np.random.choice(card_ids, size=num_txns)
    
    # Generate linear continuous unix timestamps over 6 months
    tx_start = pd.Timestamp("2026-01-01").value // 10**9
    tx_end = pd.Timestamp("2026-06-01").value // 10**9
    txn_timestamps = np.sort(np.random.randint(tx_start, tx_end, size=num_txns))
    
    # Exponentiate to simulate realistic purchase distributions (lots of small, few large)
    amounts = np.round(np.random.exponential(scale=50.0, size=num_txns) + 2.0, 2)
    
    # Vectorized assignment of categories
    categories = ["Retail", "Grocery", "Gas", "Travel", "Entertainment", "Online_Marketplace"]
    merchant_cats = np.random.choice(categories, size=num_txns)
    
    # Exact Target Class Imbalance enforcement (Strictly 0.1%)
    is_fraud = np.zeros(num_txns, dtype=int)
    num_fraud = int(num_txns * fraud_rate)
    fraud_indices = np.random.choice(num_txns, size=num_fraud, replace=False)
    is_fraud[fraud_indices] = 1
    
    # Inflate fraud amounts to model structural risk profiling
    amounts[fraud_indices] = np.round(amounts[fraud_indices] * np.random.uniform(5.0, 15.0, size=num_fraud), 2)
    
    # Simulate a geo location coordinates system for spatial-temporal check later
    latitudes = np.round(np.random.uniform(24.0, 49.0, size=num_txns), 4) # Continental US bounding box
    longitudes = np.round(np.random.uniform(-125.0, -66.0, size=num_txns), 4)
    
    df_txns = pd.DataFrame({
        "txn_id": txn_ids,
        "card_id": assigned_card_ids,
        "timestamp": txn_timestamps,
        "amount": amounts,
        "merchant_category": merchant_cats,
        "latitude": latitudes,
        "longitude": longitudes,
        "is_fraud": is_fraud
    })
    
    print("[+] Vectorized tables synthesized completely in memory.")
    return df_users, df_cards, df_txns

def build_sqlite_db(df_users, df_cards, df_txns):
    print("[+] Setting up SQLite in-memory engine and loading relational schemas...")
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    
    # Enforce constraints
    cursor.execute("PRAGMA foreign_keys = ON;")
    
    cursor.execute("""
    CREATE TABLE users (
        user_id INTEGER PRIMARY KEY,
        signup_date TEXT,
        credit_score INTEGER,
        account_status TEXT
    );""")
    
    cursor.execute("""
    CREATE TABLE cards (
        card_id INTEGER PRIMARY KEY,
        user_id INTEGER,
        card_type TEXT,
        credit_limit REAL,
        FOREIGN KEY(user_id) REFERENCES users(user_id)
    );""")
    
    cursor.execute("""
    CREATE TABLE transactions (
        txn_id INTEGER PRIMARY KEY,
        card_id INTEGER,
        timestamp INTEGER,
        amount REAL,
        merchant_category TEXT,
        latitude REAL,
        longitude REAL,
        is_fraud INTEGER,
        FOREIGN KEY(card_id) REFERENCES cards(card_id)
    );""")
    
    # Bulk Optimized Inserts
    df_users.to_sql("users", conn, if_exists="append", index=False)
    df_cards.to_sql("cards", conn, if_exists="append", index=False)
    df_txns.to_sql("transactions", conn, if_exists="append", index=False)
    
    # Create indexes to avoid table scans during analytics windowing
    cursor.execute("CREATE INDEX idx_txn_card_time ON transactions(card_id, timestamp);")
    conn.commit()
    print("[+] Database loaded and indexed successfully.")
    return conn