import pandas as pd
import numpy as np

# ======================================================
# EVALUATION STAGE
# Double Exponential Smoothing (Brown)
# ======================================================

# Load data (konsisten dengan tahap Data Understanding)
df = pd.read_excel("Income Inequality in South Africa_Dataset.xlsx")
df = df.sort_values(by='Year')

df_clean = df[['Year', 'gini_disp']].dropna().reset_index(drop=True)

Y = df_clean['gini_disp'].values.astype(float)
years = df_clean['Year'].values.astype(int)
n = len(Y)

if n < 4:
    raise ValueError("Minimal 4 data diperlukan untuk evaluasi model.")

# ------------------------------------------------------
# Parameter model (konsisten dengan Modeling stage)
# ------------------------------------------------------
alpha = 0.60

# ------------------------------------------------------
# Double Exponential Smoothing (Brown)
# ------------------------------------------------------
S1 = [Y[0]]
S2 = [Y[0]]

for t in range(1, n):
    S1.append(alpha * Y[t] + (1 - alpha) * S1[t-1])
    S2.append(alpha * S1[t] + (1 - alpha) * S2[t-1])

a = [2 * S1[i] - S2[i] for i in range(n)]
b = [((alpha / (1 - alpha)) * (S1[i] - S2[i])) if (1 - alpha) != 0 else 0.0 for i in range(n)]

# ------------------------------------------------------
# Forecast In-Sample (One-Step-Ahead)
# ------------------------------------------------------
forecast = [None]
for i in range(1, n):
    forecast.append(a[i-1] + b[i-1])

# ------------------------------------------------------
# Error Calculation (Residual)
# ------------------------------------------------------
error = [None]
abs_error = [None]
error2 = [None]

for i in range(1, n):
    e = Y[i] - forecast[i]
    error.append(e)
    abs_error.append(abs(e))
    error2.append(e**2)

# ------------------------------------------------------
# Evaluation Metrics
# ------------------------------------------------------
valid_error = [e for e in error if e is not None]
valid_abs_error = [abs_error[i] for i in range(n) if abs_error[i] is not None]
valid_error2 = [error2[i] for i in range(n) if error2[i] is not None]

MAE = np.mean(valid_abs_error)
MSE = np.mean(valid_error2)
RMSE = np.sqrt(MSE)

# MAPE (hindari pembagian nol)
valid_y = [Y[i] for i in range(1, n) if Y[i] != 0]
valid_abs_err = [abs_error[i] for i in range(1, n) if Y[i] != 0]

MAPE = (np.mean(np.array(valid_abs_err) / np.array(valid_y)) * 100) if len(valid_y) > 0 else 0.0

# ------------------------------------------------------
# Evaluation Output
# ------------------------------------------------------
print("=== Evaluation Result ===")
print(f"Model  : Double Exponential Smoothing (Brown)")
print(f"Alpha  : {alpha}")
print(f"MAE    : {MAE:.4f}")
print(f"MSE    : {MSE:.4f}")
print(f"RMSE   : {RMSE:.4f}")
print(f"MAPE   : {MAPE:.2f}%")
