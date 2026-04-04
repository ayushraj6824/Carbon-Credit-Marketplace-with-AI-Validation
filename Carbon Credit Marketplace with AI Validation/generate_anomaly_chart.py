import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt

# Load Data
data_path = "carbon_emission_dataset_with_Industry.csv"
try:
    df = pd.read_csv(data_path)
except Exception as e:
    print(f"Error loading data: {e}")
    exit(1)

ignored_cols = ['Company_ID', 'Date', 'Energy_Cost_USD', 'Carbon_Tax_USD', 
                'Strategy_Implementation_Cost_USD', 'Public_Acceptance_Index', 
                'Social_Impact_Score', 'Employment_Count', 'Expected_Carbon_Reduction_Percent', 'Expected_Renewable_Share_Percent']
df = df.drop(columns=[col for col in ignored_cols if col in df.columns], errors='ignore')

for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna(df[col].mode()[0])

def safe_divide(a, b):
    return np.where(b == 0, 0, a / b)

df['Renewable_Percentage'] = safe_divide(df['Renewable_Energy_Consumption_kWh'], df['Total_Energy_Consumption_kWh'])
mode_weights = {'Ship': 1.0, 'Rail': 1.5, 'Truck': 3.0, 'Air': 5.0}
weights_mapped = df['Supply_Chain_Transport_Mode'].map(mode_weights).fillna(2.0)
df['Transport_Impact_Score'] = df['Supply_Chain_Transport_km'] * weights_mapped
df['Efficiency_Adjusted_Output'] = df['Production_Output_Units'] * (df['Process_Efficiency_Percent'] / 100.0)

target_col = 'Carbon_Emission_tCO2e_TARGET'
X = df.drop(columns=[target_col])
y = df[target_col]

# Load anomaly models
try:
    if_pipeline = joblib.load("anomaly_model_if.pkl")
    svm_pipeline = joblib.load("anomaly_model_svm.pkl")
except Exception as e:
    print(f"Error loading models: {e}")
    exit(1)

if_preds = if_pipeline.predict(X)
svm_preds = svm_pipeline.predict(X)

if_anomalies = (if_preds == -1).sum()
svm_anomalies = (svm_preds == -1).sum()
overlap = ((if_preds == -1) & (svm_preds == -1)).sum()

plt.rcParams["figure.figsize"] = (14, 6)
plt.style.use('dark_background')

# Anomaly Bar Chart
plt.subplot(1, 2, 1)
labels = ['Isolation Forest\nAnomalies', 'One-Class SVM\nAnomalies', 'Overlap\n(Both Flagged)']
values = [if_anomalies, svm_anomalies, overlap]
colors = ['#FF5F6D', '#f1c40f', '#b33dc6']

bars = plt.bar(labels, values, color=colors)
plt.title('Anomaly Detection Comparison', fontsize=14, pad=15)
plt.ylabel('Number of Anomalies Detected')

for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 10, str(yval), ha='center', va='bottom', fontsize=12, fontweight='bold')

plt.ylim(0, max(values) * 1.2)

# Scatter plot showing Anomalies in 2D space
plt.subplot(1, 2, 2)
# sample to avoid overcrowding
np.random.seed(42)
sample_size = min(500, len(X))
sample_indices = np.random.choice(len(X), sample_size, replace=False)

x_sample = X.iloc[sample_indices]['Total_Energy_Consumption_kWh'] / 1000 # in MWh
y_sample = y.iloc[sample_indices]

combined_status = []
for idx in sample_indices:
    is_if = if_preds[idx] == -1
    is_svm = svm_preds[idx] == -1
    if is_if and is_svm:
        combined_status.append('Both Flagged')
    elif is_if:
        combined_status.append('IF Only')
    elif is_svm:
        combined_status.append('SVM Only')
    else:
        combined_status.append('Normal')

colors_map = {'Both Flagged': '#FF2A2A', 'IF Only': '#FF5F6D', 'SVM Only': '#f1c40f', 'Normal': '#00C9FF'}

for status in ['Normal', 'IF Only', 'SVM Only', 'Both Flagged']:
    mask = [s == status for s in combined_status]
    if any(mask):
        plt.scatter(x_sample[np.array(mask)], y_sample[np.array(mask)], 
                    label=status, color=colors_map[status], 
                    alpha=0.8 if status != 'Normal' else 0.4, 
                    edgecolor='w' if status != 'Normal' else 'none',
                    s=50 if status != 'Normal' else 30)

plt.title('Feature Distribution & Anomalies', fontsize=14, pad=15)
plt.xlabel('Total Energy Consumption (MWh)')
plt.ylabel('Carbon Emissions (tCO2e)')
plt.legend()
plt.grid(True, alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig('anomaly_comparison.png', dpi=300)
print("Chart saved to anomaly_comparison.png")
