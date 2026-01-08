import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/user_activity.csv")

# Convert to datetime
df["signup_date"] = pd.to_datetime(df["signup_date"])
df["session_date"] = pd.to_datetime(df["session_date"])

# Days since signup
df["days_since_signup"] = (df["session_date"] - df["signup_date"]).dt.days # type: ignore

# Retention: active after 7 days
retention = df.groupby("user_id")["days_since_signup"].max().reset_index()
retention["retained_7_days"] = retention["days_since_signup"] >= 7

# Retention rate
retention_rate = retention["retained_7_days"].mean() * 100
print(f"7-Day Retention Rate: {retention_rate:.2f}%")

# Feature usage analysis
feature_usage = df.groupby("feature_used")["user_id"].nunique()
print("\nFeature Usage:")
print(feature_usage)

# Plot feature usage
feature_usage.plot(kind="bar", title="Feature Usage Distribution")
plt.xlabel("Feature")
plt.ylabel("Unique Users")
plt.tight_layout()
plt.show()
