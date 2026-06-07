"""
Module: src/features.py
Description: Analytical feature engine pipeline executing window functions 
             and vectorized geographic spatial-temporal delta vectors.
"""

import pandas as pd
import numpy as np

def extract_features(conn):
    print("[+] Executing advanced SQL window functions across relational schemas...")
    
    # Time window sliding range simulation via UNIX timestamp matching 
    sql_query = """
    SELECT 
        t.txn_id,
        t.card_id,
        t.timestamp,
        t.amount,
        t.merchant_category,
        t.latitude,
        t.longitude,
        c.card_type,
        c.credit_limit,
        u.credit_score,
        -- Feature 1: velocity_10m (Count over dynamic range 600 seconds preceding)
        COUNT(t.txn_id) OVER(
            PARTITION BY t.card_id 
            ORDER BY t.timestamp 
            RANGE BETWEEN 600 PRECEDING AND CURRENT ROW
        ) - 1 AS velocity_10m,
        -- Feature 2: amount_deviation (Current amount vs running average)
        t.amount / AVG(t.amount) OVER(
            PARTITION BY t.card_id 
            ORDER BY t.timestamp 
            ROWS BETWEEN 30 PRECEDING AND 1 PRECEDING
        ) AS amount_deviation,
        t.is_fraud
    FROM transactions t
    JOIN cards c ON t.card_id = c.card_id
    JOIN users u ON c.user_id = u.user_id
    ORDER BY t.card_id, t.timestamp;
    """
    
    df = pd.read_sql_query(sql_query, conn)
    
    # Backfill fallback defaults for cold start records (first txn on a card)
    df["amount_deviation"] = df["amount_deviation"].fillna(1.0)
    
    # 2. Pure NumPy Spatial Velocity Extraction (Zero .iterrows loops)
    print("[+] Computing vectorized geospatial change velocities...")
    
    # Shift locations by 1 position per partition group to determine distance change vector
    df['prev_lat'] = df.groupby('card_id')['latitude'].shift(1)
    df['prev_lon'] = df.groupby('card_id')['longitude'].shift(1)
    df['prev_time'] = df.groupby('card_id')['timestamp'].shift(1)
    
    # Simple Euclidian tracking proxy for distance to avoid Haversine loop penalty
    lat_delta = df['latitude'] - df['prev_lat']
    lon_delta = df['longitude'] - df['prev_lon']
    time_delta = df['timestamp'] - df['prev_time']
    
    dist_delta = np.sqrt(lat_delta**2 + lon_delta**2)
    
    # Calculate speed degree per second, handle division by zero
    df['geo_velocity'] = np.where(time_delta > 0, dist_delta / time_delta, 0.0)
    df['geo_velocity'] = df['geo_velocity'].fillna(0.0)
    
    # Clean up tracking pointers
    df.drop(['prev_lat', 'prev_lon', 'prev_time'], axis=1, inplace=True)
    
    # Encode categorical card attributes via mapping vectors
    df = pd.get_dummies(df, columns=["card_type", "merchant_category"], drop_first=True)
    
    print(f"[+] Feature engineering matrix completed. Final shape: {df.shape}")
    return df