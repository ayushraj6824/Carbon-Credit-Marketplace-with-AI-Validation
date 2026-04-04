import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.svm import SVR, OneClassSVM
from sklearn.ensemble import IsolationForest
import json

print("🚀 Starting AI Model Training Pipeline...")

# 1. Load Data
data_path = "carbon_emission_dataset_with_Industry.csv"
try:
    df = pd.read_csv(data_path)
    print(f"✅ Loaded dataset with {len(df)} rows.")
except Exception as e:
    print(f"❌ Error loading dataset: {e}")
    exit(1)

# Drop unused columns (as requested)
ignored_cols = ['Company_ID', 'Date', 'Energy_Cost_USD', 'Carbon_Tax_USD', 
                'Strategy_Implementation_Cost_USD', 'Public_Acceptance_Index', 
                'Social_Impact_Score', 'Employment_Count', 'Expected_Carbon_Reduction_Percent', 'Expected_Renewable_Share_Percent']
df = df.drop(columns=[col for col in ignored_cols if col in df.columns], errors='ignore')

# Handle any missing values by filling with median for numeric, mode for categorical
for col in df.select_dtypes(include=np.number).columns:
    df[col] = df[col].fillna(df[col].median())
for col in df.select_dtypes(include='object').columns:
    df[col] = df[col].fillna(df[col].mode()[0])

# 2. Feature Engineering
print("⚙️ Engineering features...")
# Safe division logic
def safe_divide(a, b):
    return np.where(b == 0, 0, a / b)

df['Renewable_Percentage'] = safe_divide(df['Renewable_Energy_Consumption_kWh'], df['Total_Energy_Consumption_kWh'])

# Transport Impact Score
# Mode weighting standard heuristic based on emission intensity
mode_weights = {
    'Ship': 1.0,
    'Rail': 1.5,
    'Truck': 3.0,
    'Air': 5.0
}
# map weights based on Supply_Chain_Transport_Mode feature
weights_mapped = df['Supply_Chain_Transport_Mode'].map(mode_weights).fillna(2.0)
df['Transport_Impact_Score'] = df['Supply_Chain_Transport_km'] * weights_mapped

# Efficiency Adjusted Output
df['Efficiency_Adjusted_Output'] = df['Production_Output_Units'] * (df['Process_Efficiency_Percent'] / 100.0)

# Define X and y
target_col = 'Carbon_Emission_tCO2e_TARGET'
X = df.drop(columns=[target_col])
y = df[target_col]

# Define Feature categories
categorical_cols = ['Sector', 'Supply_Chain_Transport_Mode', 'Carbon_Reduction_Strategy', 'Industry_Sectors']
numeric_cols = [col for col in X.columns if col not in categorical_cols]

# 3. Build Preprocessor
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_cols),
        ('cat', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical_cols)
    ]
)

# 4. Define Models
models = {
    "Linear Regression": LinearRegression(),
    "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    "Gradient Boosting Regressor": GradientBoostingRegressor(n_estimators=100, random_state=42),
    "Support Vector Regressor": SVR(kernel='rbf', C=1.0, epsilon=0.1)
}

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"📊 Training distribution: {len(X_train)} train | {len(X_test)} test")

# 6. Train and Evaluate
results = []
best_model = None
best_r2_score = -np.inf
best_model_name = ""

print("\n🏋️ Training Models (this might take a minute)...")
for name, model in models.items():
    print(f"-> Training {name}...")
    pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', model)])
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    results.append({
        "Model": name,
        "R2 Score": r2,
        "MAE": mae,
        "RMSE": rmse,
        "pipeline": pipeline,
        "y_pred": y_pred # Keep preds for charts
    })
    
    if r2 > best_r2_score:
        best_r2_score = r2
        best_model = pipeline
        best_model_name = name

# Sort results by R2 descending
results.sort(key=lambda x: x['R2 Score'], reverse=True)

# Print Comparison Table
print("\n📝 === MODEL COMPARISON TABLE ===")
print(f"{'Model Name':<30} | {'R2 Score':<10} | {'MAE':<10} | {'RMSE':<10}")
print("-" * 70)
for res in results:
    print(f"{res['Model']:<30} | {res['R2 Score']:.4f}     | {res['MAE']:.4f}     | {res['RMSE']:.4f}")
print("-" * 70)

print(f"\n🏆 Best Model: {best_model_name} (R2: {best_r2_score:.4f})")

# 7. Save Best Model and Metrics
joblib.dump(best_model, "best_model.pkl")
print("💾 Best model saved to 'best_model.pkl'")

# Extract feature importances if RF is available
feature_importances = {}
try:
    if best_model_name == "Random Forest Regressor":
        rf_model = best_model.named_steps['model']
        feature_names = numeric_cols + list(best_model.named_steps['preprocessor'].named_transformers_['cat'].get_feature_names_out(categorical_cols))
        importances = rf_model.feature_importances_
        feature_importances = {name: float(imp) for name, imp in zip(feature_names, importances)}
        feature_importances = dict(sorted(feature_importances.items(), key=lambda item: item[1], reverse=True))
except Exception as e:
    print(f"⚠️ Could not extract feature importances: {e}")

# Save metrics for the best model
best_res = next(res for res in results if res['Model'] == best_model_name)
metrics = {
    "model_name": best_res["Model"],
    "r2": best_res["R2 Score"],
    "mae": best_res["MAE"],
    "rmse": best_res["RMSE"],
    "feature_importances": feature_importances
}
with open("metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)
print("💾 Best model metrics saved to 'metrics.json'")

# Train Anomaly Detection Models
print("\n🔍 Training Dual-Models for Anomaly Detection...")

# 1. Isolation Forest
iso_forest = IsolationForest(contamination=0.05, random_state=42)
if_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', iso_forest)])
if_pipeline.fit(X)
if_preds = if_pipeline.predict(X)

# 2. One-Class SVM
oc_svm = OneClassSVM(nu=0.05, kernel="rbf", gamma="scale")
svm_pipeline = Pipeline(steps=[('preprocessor', preprocessor), ('model', oc_svm)])
svm_pipeline.fit(X)
svm_preds = svm_pipeline.predict(X)

# Extrapolate Anomalies (-1 is anomaly)
if_anomalies = (if_preds == -1).sum()
svm_anomalies = (svm_preds == -1).sum()
overlap = ((if_preds == -1) & (svm_preds == -1)).sum()

print("\n📉 === ANOMALY MODEL COMPARISON ===")
print(f"Isolation Forest Anomalies Detected : {if_anomalies}")
print(f"One-Class SVM Anomalies Detected    : {svm_anomalies}")
print(f"Overlap (Agreed Boundaries)         : {overlap}")

joblib.dump(if_pipeline, "anomaly_model_if.pkl")
joblib.dump(svm_pipeline, "anomaly_model_svm.pkl")
print("💾 Both Anomaly Models saved successfully!")

# 8. Extra Features (Charts)
print("📈 Generating Model Comparison Charts...")
model_names = [res['Model'] for res in results]
r2_scores = [res['R2 Score'] for res in results]
mae_scores = [res['MAE'] for res in results]

plt.rcParams["figure.figsize"] = (14, 6)
plt.style.use('dark_background')

# Consistent colors: Linear -> Blue, RF -> Green, GB -> Purple, SVR -> Orange
color_map = {
    "Linear Regression": "#00C9FF",
    "Random Forest Regressor": "#38ef7d",
    "Gradient Boosting Regressor": "#b33dc6",
    "Support Vector Regressor": "#f1c40f"
}
colors = [color_map.get(m, '#ffffff') for m in model_names]

# R2 Comparison
plt.subplot(1, 2, 1)
bars = plt.bar(model_names, r2_scores, color=colors)
plt.title('R² Score Comparison', fontsize=14, pad=15)
plt.ylabel('R² Score')
plt.xticks(rotation=15, ha='right')

# Add value labels on bars
for bar in bars:
    yval = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2, yval + 0.01, f"{yval:.3f}", ha='center', va='bottom', fontsize=10, fontweight='bold')
    
plt.ylim(0, 1.1)

# Actual vs Predicted for Best Model
plt.subplot(1, 2, 2)
# sample to avoid overcrowding
sample_size = min(300, len(y_test))
sample_indices = np.random.choice(len(y_test), sample_size, replace=False)
plt.scatter(y_test.iloc[sample_indices], best_res['y_pred'][sample_indices], alpha=0.6, color=color_map.get(best_model_name, '#00C9FF'), edgecolor='w', linewidth=0.5)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='#FF5F6D', linewidth=2, linestyle='--')
plt.title(f'Actual vs Predicted ({best_model_name})', fontsize=14, pad=15)
plt.xlabel('Actual Carbon Emissions')
plt.ylabel('Predicted Carbon Emissions')
plt.grid(True, alpha=0.2, linestyle='--')

plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300)
print("🖼️ Chart saved as 'model_comparison.png'.")

print("✨ Pipeline Complete! Ready for API integration.")
