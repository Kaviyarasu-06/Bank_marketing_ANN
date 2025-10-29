# train_model.py
import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingClassifier

# Load data
df = pd.read_csv("bank.csv")

# Encode target variable first (yes=1, no=0)
df['deposit'] = df['deposit'].map({'yes': 1, 'no': 0})

# Label encode categorical features
label_encoders = {}
for col in df.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# Split data
X = df.drop('deposit', axis=1)
y = df['deposit']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train model
model = GradientBoostingClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model, scaler, and encoders
with open("deposit_model.pkl", "wb") as f:
    pickle.dump((model, scaler, label_encoders), f)

print("✅ Model trained and saved as deposit_model.pkl")
