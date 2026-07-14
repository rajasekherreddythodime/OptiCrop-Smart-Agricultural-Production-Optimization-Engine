"""
generate_data.py
Creates a synthetic but agronomically realistic crop-recommendation dataset.
Each crop has typical ranges for N, P, K, temperature, humidity, pH, rainfall
(based on general agronomy references). We sample around those ranges to
build a labeled dataset for classification.
"""

import numpy as np
import pandas as pd

np.random.seed(42)

# crop: (N, P, K, temperature, humidity, ph, rainfall) -> (mean, std)
CROP_PROFILES = {
    "rice":        {"N": (80, 10), "P": (45, 8),  "K": (40, 8),  "temperature": (25, 2), "humidity": (82, 4), "ph": (6.2, 0.4), "rainfall": (230, 30)},
    "maize":       {"N": (75, 10), "P": (48, 8),  "K": (20, 6),  "temperature": (23, 3), "humidity": (63, 6), "ph": (6.3, 0.4), "rainfall": (85, 20)},
    "chickpea":    {"N": (40, 8),  "P": (67, 8),  "K": (80, 8),  "temperature": (19, 3), "humidity": (16, 4), "ph": (7.3, 0.4), "rainfall": (80, 15)},
    "kidneybeans": {"N": (21, 6),  "P": (67, 8),  "K": (20, 5),  "temperature": (18, 2), "humidity": (21, 4), "ph": (5.8, 0.4), "rainfall": (105, 15)},
    "pigeonpeas":  {"N": (21, 6),  "P": (67, 8),  "K": (20, 5),  "temperature": (27, 3), "humidity": (48, 8), "ph": (5.8, 0.4), "rainfall": (150, 25)},
    "mothbeans":   {"N": (21, 6),  "P": (48, 8),  "K": (20, 5),  "temperature": (28, 2), "humidity": (53, 8), "ph": (6.8, 0.4), "rainfall": (50, 12)},
    "mungbean":    {"N": (21, 6),  "P": (47, 8),  "K": (20, 5),  "temperature": (28, 2), "humidity": (85, 4), "ph": (6.7, 0.4), "rainfall": (50, 12)},
    "blackgram":   {"N": (40, 6),  "P": (67, 8),  "K": (19, 5),  "temperature": (29, 2), "humidity": (65, 6), "ph": (7.1, 0.4), "rainfall": (68, 12)},
    "lentil":      {"N": (18, 5),  "P": (68, 8),  "K": (19, 5),  "temperature": (24, 3), "humidity": (65, 6), "ph": (6.9, 0.4), "rainfall": (46, 10)},
    "pomegranate": {"N": (18, 5),  "P": (18, 4),  "K": (40, 6),  "temperature": (21, 3), "humidity": (90, 3), "ph": (6.4, 0.3), "rainfall": (107, 15)},
    "banana":      {"N": (100, 10),"P": (82, 8),  "K": (50, 8),  "temperature": (27, 2), "humidity": (80, 4), "ph": (5.9, 0.3), "rainfall": (105, 15)},
    "mango":       {"N": (20, 6),  "P": (27, 6),  "K": (30, 6),  "temperature": (32, 2), "humidity": (50, 6), "ph": (5.8, 0.4), "rainfall": (95, 15)},
    "grapes":      {"N": (23, 6),  "P": (132, 10),"K": (200, 12),"temperature": (24, 3), "humidity": (82, 3), "ph": (6.0, 0.3), "rainfall": (70, 12)},
    "watermelon":  {"N": (100, 8), "P": (17, 5),  "K": (50, 8),  "temperature": (26, 2), "humidity": (85, 4), "ph": (6.5, 0.3), "rainfall": (48, 10)},
    "muskmelon":   {"N": (100, 8), "P": (18, 5),  "K": (50, 8),  "temperature": (28, 2), "humidity": (92, 3), "ph": (6.4, 0.3), "rainfall": (24, 8)},
    "apple":       {"N": (21, 6),  "P": (134, 10),"K": (200, 12),"temperature": (22, 2), "humidity": (92, 3), "ph": (5.9, 0.3), "rainfall": (113, 15)},
    "orange":      {"N": (20, 6),  "P": (17, 5),  "K": (10, 4),  "temperature": (23, 3), "humidity": (92, 3), "ph": (7.0, 0.3), "rainfall": (110, 15)},
    "papaya":      {"N": (50, 8),  "P": (59, 8),  "K": (50, 8),  "temperature": (34, 2), "humidity": (92, 3), "ph": (6.7, 0.3), "rainfall": (140, 20)},
    "coconut":     {"N": (22, 6),  "P": (17, 5),  "K": (31, 6),  "temperature": (28, 2), "humidity": (95, 2), "ph": (5.9, 0.3), "rainfall": (175, 20)},
    "cotton":      {"N": (118, 10),"P": (46, 8),  "K": (20, 5),  "temperature": (24, 2), "humidity": (80, 4), "ph": (6.9, 0.4), "rainfall": (80, 15)},
    "jute":        {"N": (78, 8),  "P": (47, 8),  "K": (40, 6),  "temperature": (25, 2), "humidity": (80, 4), "ph": (6.7, 0.4), "rainfall": (175, 20)},
    "coffee":      {"N": (101, 10),"P": (28, 6),  "K": (30, 6),  "temperature": (25, 2), "humidity": (58, 6), "ph": (6.8, 0.4), "rainfall": (160, 20)},
}

N_PER_CROP = 120  # rows per crop -> ~2640 total rows
rows = []

for crop, profile in CROP_PROFILES.items():
    for _ in range(N_PER_CROP):
        row = {"label": crop}
        for feature, (mean, std) in profile.items():
            value = np.random.normal(mean, std)
            if feature in ("N", "P", "K"):
                value = max(0, round(value))
            elif feature == "ph":
                value = round(np.clip(value, 3.5, 9.5), 2)
            elif feature == "humidity":
                value = round(np.clip(value, 10, 100), 2)
            else:
                value = round(max(0, value), 2)
            row[feature] = value
        rows.append(row)

df = pd.DataFrame(rows)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
df.to_csv("/home/claude/opticrop/data/crop_data.csv", index=False)
print(df.shape)
print(df.head())
