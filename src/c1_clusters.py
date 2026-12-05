# Part C tasks 1 and 2: K-means segments
# The churn label is only used to describe the segments, never to build them

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

subs = pd.read_csv("data/clean/subscribers.csv")
cluster_cols = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

# ---------- task 1: scale and try K = 2 to 8 ----------
scaler = StandardScaler()
X = scaler.fit_transform(subs[cluster_cols])

print("--- Inertia and silhouette for K = 2 to 8 ---")
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42)
    km.fit(X)
    sil = silhouette_score(X, km.labels_)
    rows.append([k, round(km.inertia_, 1), round(sil, 3)])
table = pd.DataFrame(rows, columns=["K", "inertia", "silhouette"])
print(table.to_string(index=False))

# ---------- final model: K = 4 ----------
K = 4
kmeans = KMeans(n_clusters=K, n_init=10, random_state=42)
kmeans.fit(X)
subs["segment_id"] = kmeans.labels_

# ---------- task 2: profile each segment ----------
print("\n--- Segment profile (K = 4) ---")
profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "size"),
    mean_tenure=("tenure_months", "mean"),
    mean_hours=("hours_watched_per_week", "mean"),
    mean_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
)

# name the segments from the numbers (cluster numbers are only labels)
premium_id = profile["mean_recharge"].idxmax()
at_risk_id = profile["churn_rate"].idxmax()
names = {}
names[premium_id] = "Premium"
names[at_risk_id] = "At-Risk"
others = [i for i in profile.index if i not in names]
# of the two left, the one with the higher recharge is the mid-tier one
others = sorted(others, key=lambda i: profile.loc[i, "mean_recharge"], reverse=True)
names[others[0]] = "Loyal Mid-Tier"
names[others[1]] = "Light Basic"

profile["segment_name"] = [names[i] for i in profile.index]
print(profile.round(2).to_string())

subs["segment_name"] = subs["segment_id"].map(names)

# ---------- assign a new subscriber by hand ----------
print("\n--- New subscriber: tenure 4, 15 hours per week, recharge INR 520 ---")
new_sub = pd.DataFrame([[4, 15, 520]], columns=cluster_cols)

# step 1: scale it with the fitted scaler
new_scaled = scaler.transform(new_sub)[0]
print("Scaled values:", new_scaled.round(3))

# step 2: Euclidean distance to every centroid (square, add, square root)
distances = []
for i in range(K):
    centroid = kmeans.cluster_centers_[i]
    total = 0
    for j in range(3):
        diff = new_scaled[j] - centroid[j]
        total = total + diff * diff
    distance = total ** 0.5
    distances.append(distance)
    print("Distance to segment", i, "(" + names[i] + "):", round(distance, 3))

# step 3: nearest centroid
nearest = int(np.argmin(distances))
print("Nearest by hand:", nearest, "(" + names[nearest] + ")")

# step 4: check against kmeans.predict
predicted = int(kmeans.predict(new_scaled.reshape(1, -1))[0])
print("kmeans.predict says:", predicted, "(" + names[predicted] + ")")
print("They agree:", nearest == predicted)

# ---------- save ----------
os.makedirs("outputs", exist_ok=True)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("\nWrote outputs/segments.csv with", len(subs), "rows")
