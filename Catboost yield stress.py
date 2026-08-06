# ============================================================
# CATBOOST + GA (Q1 PUBLICATION READY + FULL OUTPUTS)
# Dataset: Article0.xlsx - Sheet2
# ============================================================
 
import os
import random
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import shap
from catboost import CatBoostRegressor
from deap import base, creator, tools, algorithms
from catboost import CatBoostRegressor
 
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
 
# ============================================================
# OUTPUT FOLDER
# ============================================================
 
RESULTS_DIR = "CATBOOST_GA_PUBLICATION_RESULTS y"
 
subfolders = ["Statistics", "GA", "Metrics", "Parity", "Residuals", "SHAP"]
 
for f in subfolders:
    os.makedirs(os.path.join(RESULTS_DIR, f), exist_ok=True)
 
# ============================================================
# DATA
# ============================================================
 
df = pd.read_excel("essai empirique y.xlsx", sheet_name="Sheet2")
df.columns = df.columns.str.strip()
df = df.apply(pd.to_numeric, errors="coerce").dropna()
 
features = ["Slump flow (cm)", "V-Funnel flow (s)", "L-Box ratio"]
target = "Yield stress (Pa)"
 
X = df[features]
y = df[target]
 
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
 
cv = KFold(n_splits=10, shuffle=True, random_state=42)
 
# ============================================================
# STATISTICAL / EXPLORATORY ANALYSIS
# ============================================================
 
# --- Descriptive statistics ---
desc_stats = df[features + [target]].describe().T
desc_stats.to_excel(f"{RESULTS_DIR}/Statistics/descriptive_statistics.xlsx")
 
# --- Histograms (distribution of each variable) ---
n_cols = len(features) + 1
fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 4))
 
for ax, col in zip(axes, features + [target]):
    ax.hist(df[col], bins=20, color="steelblue", edgecolor="black", alpha=0.8)
    ax.set_title(col)
    ax.set_xlabel(col)
    ax.set_ylabel("Frequency")
 
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/Statistics/histograms.png", dpi=300)
plt.close()
 
# --- Scatter plots: each feature vs target ---
fig, axes = plt.subplots(1, len(features), figsize=(5 * len(features), 4))
 
for ax, col in zip(axes, features):
    ax.scatter(df[col], df[target], alpha=0.6, color="darkorange", edgecolor="k")
    ax.set_xlabel(col)
    ax.set_ylabel(target)
    ax.set_title(f"{col} vs {target}")
 
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/Statistics/scatter_vs_target.png", dpi=300)
plt.close()
 
# --- Pairwise scatter matrix (all variables) ---
sns.pairplot(df[features + [target]], diag_kind="hist", corner=True)
plt.savefig(f"{RESULTS_DIR}/Statistics/pairplot.png", dpi=300)
plt.close()
 
# --- Correlation matrix (heatmap + values) ---
corr_matrix = df[features + [target]].corr()
corr_matrix.to_excel(f"{RESULTS_DIR}/Statistics/correlation_matrix.xlsx")
 
plt.figure(figsize=(7, 6))
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="coolwarm",
            square=True, cbar_kws={"label": "Pearson correlation"})
plt.title("Correlation Matrix")
plt.tight_layout()
plt.savefig(f"{RESULTS_DIR}/Statistics/correlation_heatmap.png", dpi=300)
plt.close()
 
# ============================================================
# GA HISTORY
# ============================================================
 
ga_history = []
 
# ============================================================
# FITNESS FUNCTION
# ============================================================
 
def build_model(individual):
 
    (
        iterations,
        depth,
        learning_rate,
        l2_leaf_reg,
        bagging_temperature,
        random_strength
    ) = individual
 
    iterations = int(np.clip(iterations, 100, 300))
    depth = int(np.clip(depth, 2, 10))
    learning_rate = float(np.clip(learning_rate, 0.01, 0.3))
    l2_leaf_reg = float(np.clip(l2_leaf_reg, 1, 10))
    bagging_temperature = float(np.clip(bagging_temperature, 0, 5))
    random_strength = float(np.clip(random_strength, 0, 5))
 
    model = CatBoostRegressor(
        iterations=iterations,
        depth=depth,
        learning_rate=learning_rate,
        l2_leaf_reg=l2_leaf_reg,
        bagging_temperature=bagging_temperature,
        random_strength=random_strength,
        loss_function="RMSE",
        random_state=42,
        verbose=False
    )
 
    return model
 
 
def fitness(individual):
 
    model = build_model(individual)
 
    scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="r2")
    score = scores.mean()
 
    ga_history.append(score)
 
    return (score,)
 
# ============================================================
# DEAP SETUP
# ============================================================
 
if "FitnessMax" not in creator.__dict__:
    creator.create("FitnessMax", base.Fitness, weights=(1.0,))
if "Individual" not in creator.__dict__:
    creator.create("Individual", list, fitness=creator.FitnessMax)
 
toolbox = base.Toolbox()
 
toolbox.register("iterations", random.uniform, 100, 300)
toolbox.register("depth", random.uniform, 2, 10)
toolbox.register("learning_rate", random.uniform, 0.01, 0.3)
toolbox.register("l2_leaf_reg", random.uniform, 1, 10)
toolbox.register("bagging_temperature", random.uniform, 0, 5)
toolbox.register("random_strength", random.uniform, 0, 5)
 
toolbox.register("individual", tools.initCycle, creator.Individual,
                 (toolbox.iterations, toolbox.depth, toolbox.learning_rate,
                  toolbox.l2_leaf_reg, toolbox.bagging_temperature,
                  toolbox.random_strength), n=1)
 
toolbox.register("population", tools.initRepeat, list, toolbox.individual)
toolbox.register("evaluate", fitness)
toolbox.register("mate", tools.cxBlend, alpha=0.4)
toolbox.register("select", tools.selTournament, tournsize=3)
 
def mutate(ind):
 
    bounds = [
        (100, 300),
        (2, 10),
        (0.01, 0.3),
        (1, 10),
        (0, 5),
        (0, 5)
    ]
 
    for i in range(len(ind)):
        span = bounds[i][1] - bounds[i][0]
        ind[i] += random.gauss(0, 0.1 * span)
        ind[i] = np.clip(ind[i], bounds[i][0], bounds[i][1])
 
    return (ind,)
 
toolbox.register("mutate", mutate)
 
# ============================================================
# RUN GA
# ============================================================
 
population = toolbox.population(n=40)
 
algorithms.eaSimple(
    population,
    toolbox,
    cxpb=0.6,
    mutpb=0.2,
    ngen=40,
    verbose=True
)
 
best = tools.selBest(population, 1)[0]
print("BEST:", best)
 
# ============================================================
# CLEAN BEST PARAMETERS
# ============================================================
 
iterations = int(np.clip(best[0], 100, 300))
depth = int(np.clip(best[1], 2, 10))
learning_rate = float(np.clip(best[2], 0.01, 0.3))
l2_leaf_reg = float(np.clip(best[3], 1, 10))
bagging_temperature = float(np.clip(best[4], 0, 5))
random_strength = float(np.clip(best[5], 0, 5))
 
print("\n===== OPTIMIZED PARAMETERS =====")
print("iterations =", iterations)
print("depth =", depth)
print("learning_rate =", learning_rate)
print("l2_leaf_reg =", l2_leaf_reg)
print("bagging_temperature =", bagging_temperature)
print("random_strength =", random_strength)
# ============================================================
# SAVE HYPERPARAMETERS (PUBLICATION READY)
# ============================================================

hyperparams = pd.DataFrame([{
    "iterations": iterations,
    "depth": depth,
    "learning_rate": learning_rate,
    "l2_leaf_reg": l2_leaf_reg,
    "bagging_temperature": bagging_temperature,
    "random_strength": random_strength
}])

# Save Excel
hyperparams.to_excel(
    f"{RESULTS_DIR}/Metrics/best_hyperparameters.xlsx",
    index=False
)

# Save TXT
with open(f"{RESULTS_DIR}/Metrics/best_hyperparameters.txt", "w") as f:
    f.write("=== OPTIMIZED CATBOOST-GA HYPERPARAMETERS ===\n\n")
    f.write(f"iterations           = {iterations}\n")
    f.write(f"depth                = {depth}\n")
    f.write(f"learning_rate        = {learning_rate:.6f}\n")
    f.write(f"l2_leaf_reg          = {l2_leaf_reg:.6f}\n")
    f.write(f"bagging_temperature  = {bagging_temperature:.6f}\n")
    f.write(f"random_strength      = {random_strength:.6f}\n")

print("\nBest CatBoost hyperparameters saved successfully.")
print(hyperparams)
 
# ============================================================
# FINAL MODEL
# ============================================================
 
model = build_model(best)
model.fit(X_train, y_train)
 
# ============================================================
# EXPORT MODEL FOR THE STREAMLIT APP
# ============================================================
 
model.save_model(f"{RESULTS_DIR}/Metrics/yield_stress_model.cbm")
model.save_model("yield_stress_model.cbm")  # also save a copy at the root, next to app.py
print("\nModel exported: yield_stress_model.cbm")
 
# ============================================================
# PREDICTIONS
# ============================================================
 
y_train_pred = model.predict(X_train)
y_test_pred = model.predict(X_test)
 
# ============================================================
# METRICS
# ============================================================
 
r2_train = r2_score(y_train, y_train_pred)
r2_test = r2_score(y_test, y_test_pred)
 
rmse = np.sqrt(mean_squared_error(y_test, y_test_pred))
mae = mean_absolute_error(y_test, y_test_pred)
 
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="r2")
 
metrics = pd.DataFrame({
    "R2_Train": [r2_train],
    "R2_Test": [r2_test],
    "RMSE": [rmse],
    "MAE": [mae],
    "CV_Mean": [cv_scores.mean()],
    "CV_STD": [cv_scores.std()]
})
 
metrics.to_excel(f"{RESULTS_DIR}/Metrics/metrics.xlsx", index=False)
 
print(metrics)
 
# ============================================================
# PARITY PLOT (TRAIN + TEST + R2)
# ============================================================
 
plt.figure(figsize=(7, 7))
 
plt.scatter(y_train, y_train_pred, label="Train", alpha=0.6)
plt.scatter(y_test, y_test_pred, label="Test", marker="s")
 
m1 = min(y.min(), y_test_pred.min())
m2 = max(y.max(), y_test_pred.max())
 
plt.plot([m1, m2], [m1, m2], "r--")
 
plt.text(
    0.05, 0.95,
    f"R\u00b2 Train = {r2_train:.3f}\nR\u00b2 Test = {r2_test:.3f}",
    transform=plt.gca().transAxes,
    bbox=dict(facecolor="white", alpha=0.8)
)
 
plt.xlabel("Experimental")
plt.ylabel("Predicted")
plt.legend()
plt.title("Parity Plot (CatBoost-GA)")
plt.savefig(f"{RESULTS_DIR}/Parity/parity.png", dpi=300)
plt.close()
 
# ============================================================
# RESIDUALS
# ============================================================
 
residuals = y_test - y_test_pred
 
plt.figure()
plt.scatter(y_test_pred, residuals)
plt.axhline(0, color="red")
plt.xlabel("Predicted")
plt.ylabel("Residuals")
plt.title("Residuals Plot")
plt.savefig(f"{RESULTS_DIR}/Residuals/residuals.png", dpi=300)
plt.close()
 
# ============================================================
# GA CONVERGENCE
# ============================================================
 
plt.figure()
plt.plot(ga_history)
plt.xlabel("Evaluation")
plt.ylabel("Fitness (CV R2)")
plt.title("GA Convergence")
plt.savefig(f"{RESULTS_DIR}/GA/convergence.png", dpi=300)
plt.close()
 
# ============================================================
# SHAP ANALYSIS
# ============================================================
 
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test)
 
shap.summary_plot(shap_values, X_test, show=False)
plt.savefig(f"{RESULTS_DIR}/SHAP/shap_summary.png", dpi=300, bbox_inches="tight")
plt.close()
 
shap.summary_plot(shap_values, X_test, plot_type="bar", show=False)
plt.savefig(f"{RESULTS_DIR}/SHAP/shap_bar.png", dpi=300, bbox_inches="tight")
plt.close()
 
print("DONE - ALL RESULTS SAVED")