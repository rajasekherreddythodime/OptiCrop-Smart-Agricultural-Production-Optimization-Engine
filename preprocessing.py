"""
preprocessing.py
Loads the raw CSV, checks for missing values, splits features/labels,
and scales the numeric features using StandardScaler.
"""

import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split

FEATURES = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]


def load_data(path="data/crop_data.csv"):
    df = pd.read_csv(path)
    df = df.dropna()  # drop any missing rows (safety net)
    return df


def split_and_scale(df, test_size=0.2, random_state=42):
    X = df[FEATURES]
    y = df["label"]

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=test_size, random_state=random_state, stratify=y_encoded
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, le
