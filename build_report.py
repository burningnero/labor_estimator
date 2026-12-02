import json
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ------------------------------------------------------------------
# 1. Simulate Commercial Lawn Care & Leaf Removal Dataset (N = 1,200)
# ------------------------------------------------------------------
np.random.seed(42)
n = 1200

service_types = np.random.choice(
    ["standard_mow", "bagged_mow", "leaf_cleanup", "cleanup_plus_mow"],
    size=n,
    p=[0.30, 0.25, 0.25, 0.20],
)
turf_sqft = np.random.lognormal(mean=np.log(8500), sigma=0.45, size=n).clip(2000, 45000)
canopy_cover_pct = np.random.beta(2.2, 2.8, size=n)
landscape_bed_count = np.random.poisson(lam=4, size=n).clip(0, 15)
obstacle_score = np.random.randint(1, 6, size=n)
curb_access_distance_ft = np.random.uniform(15, 180, size=n)
days_since_last_visit = np.random.choice([7, 10, 14, 21, 30], size=n, p=[0.4, 0.2, 0.2, 0.1, 0.1])
precip_7d_inches = np.random.exponential(scale=0.65, size=n).clip(0, 4.5)
wind_gust_max_7d_mph = np.random.normal(24, 9, size=n).clip(8, 58)

base_mow = (turf_sqft / 10000.0) * 0.65
service_mult = np.select(
    [
        service_types == "standard_mow",
        service_types == "bagged_mow",
        service_types == "leaf_cleanup",
        service_types == "cleanup_plus_mow",
    ],
    [1.0, 1.35, 1.85, 2.35],
)
is_leaf_job = np.isin(service_types, ["leaf_cleanup", "cleanup_plus_mow"]).astype(float)

leaf_load = (
    is_leaf_job
    * (turf_sqft / 10000.0)
    * canopy_cover_pct
    * 2.4
    * (1 + 0.18 * precip_7d_inches)
    * (1 + 0.012 * np.maximum(0, wind_gust_max_7d_mph - 20))
)
friction = (
    0.08 * landscape_bed_count
    + 0.14 * obstacle_score
    + 0.003 * curb_access_distance_ft * is_leaf_job
    + 0.02 * (days_since_last_visit - 7)
)
noise = np.random.lognormal(mean=0.0, sigma=0.14, size=n)
actual_man_hours = ((base_mow * service_mult + leaf_load + friction) * noise).clip(0.5, None)

df = pd.DataFrame({
    "service_type": service_types,
    "turf_sqft": np.round(turf_sqft, 0),
    "canopy_cover_pct": np.round(canopy_cover_pct, 3),
    "landscape_bed_count": landscape_bed_count,
    "obstacle_score": obstacle_score,
    "curb_access_distance_ft": np.round(curb_access_distance_ft, 1),
    "days_since_last_visit": days_since_last_visit,
    "precip_7d_inches": np.round(precip_7d_inches, 2),
    "wind_gust_max_7d_mph": np.round(wind_gust_max_7d_mph, 1),
    "actual_man_hours": np.round(actual_man_hours, 2),
})

# ------------------------------------------------------------------
# 2. Train Baseline, Mean GBR, and Asymmetric Quantile GBR (tau=0.65)
# ------------------------------------------------------------------
features = [c for c in df.columns if c != "actual_man_hours"]
X_train, X_test, y_train, y_test = train_test_split(
    df[features], df["actual_man_hours"], test_size=0.25, random_state=42
)

cat_cols = ["service_type"]
num_cols = [c for c in features if c not in cat_cols]

preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ("num", StandardScaler(), num_cols),
])

models = {
    "Ridge Baseline": Pipeline([("prep", preprocessor), ("reg", Ridge(alpha=1.0))]),
    "GBR Mean (q=0.50)": Pipeline([
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(
            loss="squared_error", n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42
        )),
    ]),
    "GBR Quantile (q=0.65)": Pipeline([
        ("prep", preprocessor),
        ("reg", GradientBoostingRegressor(
            loss="quantile", alpha=0.65, n_estimators=150, max_depth=4, learning_rate=0.05, random_state=42
        )),
    ]),
}

HOURLY_RATE = 75.0
COST_RATE = 45.0
preds_store = {}
metrics_rows = []

for name, pipe in models.items():
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test).clip(0.5, None)
    preds_store[name] = preds

    mae = mean_absolute_error(y_test, preds)
    rmse_usd = np.sqrt(mean_squared_error(y_test, preds)) * HOURLY_RATE
    underbid_rate = np.mean(y_test > 1.20 * preds) * 100
    quoted_rev = np.sum(preds * HOURLY_RATE)
    actual_cost = np.sum(y_test * COST_RATE)
    quoted_margin = np.sum(preds * (HOURLY_RATE - COST_RATE))
    margin_real = ((quoted_rev - actual_cost) / quoted_margin) * 100

    metrics_rows.append(
        f"<tr><td><strong>{name}</strong></td>"
        f"<td>{mae:.3f} hrs</td><td>${rmse_usd:.2f}</td>"
        f"<td>{underbid_rate:.1f}%</td><td>{margin_real:.1f}%</td></tr>"
    )

# ------------------------------------------------------------------
# 3. Export Trained GBR Trees to Compact JSON for Client-Side JS
# ------------------------------------------------------------------
def export_gbr(pipe):
    prep = pipe.named_steps["prep"]
    reg = pipe.named_steps["reg"]
    cats = prep.named_transformers_["cat"].categories_[0].tolist()
    scaler = prep.named_transformers_["num"]
    init_pred = float(reg.init_.predict(np.zeros((1, len(cats) + len(scaler.mean_)))).ravel()[0])

    trees = []
    for est in reg.estimators_.ravel():
        t = est.tree_
        trees.append({
            "f": t.feature.tolist(),
            "t": [round(float(x), 5) for x in t.threshold],
            "l": t.children_left.tolist(),
            "r": t.children_right.tolist(),
            "v": [round(float(x[0, 0]), 5) for x in t.value],
        })
    return {
        "cats": cats,
        "mean": [round(float(x), 5) for x in scaler.mean_],
        "scale": [round(float(x), 5) for x in scaler.scale_],
        "init": round(init_pred, 5),
        "lr": float(reg.learning_rate),
        "trees": trees,
    }

models_json = json.dumps(
    {
        "q50": export_gbr(models["GBR Mean (q=0.50)"]),
        "q65": export_gbr(models["GBR Quantile (q=0.65)"]),
    },
    separators=(",", ":"),
)

# ------------------------------------------------------------------
# 4. Interactive Graphical Analysis (Clean Bright Editorial Theme)
# ------------------------------------------------------------------
max_val = float(max(y_test.max(), preds_store["GBR Quantile (q=0.65)"].max())) * 1.05
fig1 = go.Figure()
fig1.add_trace(go.Scatter(
    x=preds_store["GBR Mean (q=0.50)"], y=y_test, mode="markers",
    name="GBR Mean (q=0.50)", marker=dict(color="#64748B", size=6, opacity=0.45),
    hovertemplate="Predicted: %{x:.2f} hrs<br>Actual: %{y:.2f} hrs<extra>Mean</extra>",
))
fig1.add_trace(go.Scatter(
    x=preds_store["GBR Quantile (q=0.65)"], y=y_test, mode="markers",
    name="GBR Quantile (q=0.65)", marker=dict(color="#2D6A4F", size=6, opacity=0.65),
    hovertemplate="Predicted: %{x:.2f} hrs<br>Actual: %{y:.2f} hrs<extra>Quantile 0.65</extra>",
))
fig1.add_trace(go.Scatter(
    x=[0, max_val], y=[0, max_val], mode="lines", name="Perfect Forecast (y = x)",
    line=dict(color="#1E293B", width=1.5, dash="dash"),
))
fig1.add_trace(go.Scatter(
    x=[0, max_val], y=[0, max_val * 1.20], mode="lines", name="Severe Underbid Line (+20%)",
    line=dict(color="#C15B3E", width=1.5, dash="dot"),
))
fig1.update_layout(
    template="plotly_white", title="Actual vs. Predicted Labor Demand (Man-Hours)",
    xaxis_title="Predicted Man-Hours", yaxis_title="Actual Man-Hours",
    height=460, legend=dict(orientation="h", y=-0.18),
    margin=dict(t=55, b=80, l=55, r=25),
)

err_mean = (preds_store["GBR Mean (q=0.50)"] - y_test) * HOURLY_RATE
err_q65 = (preds_store["GBR Quantile (q=0.65)"] - y_test) * HOURLY_RATE

fig2 = go.Figure()
fig2.add_trace(go.Histogram(
    x=err_mean, name="GBR Mean (q=0.50)", marker_color="#94A3B8", opacity=0.55, nbinsx=35,
))
fig2.add_trace(go.Histogram(
    x=err_q65, name="GBR Quantile (q=0.65)", marker_color="#2D6A4F", opacity=0.65, nbinsx=35,
))
fig2.add_vline(x=0, line_dash="dash", line_color="#1E293B", annotation_text="Break-Even ($0)")
fig2.update_layout(
    template="plotly_white", barmode="overlay",
    title="Pricing Error Distribution (Negative = Unprofitable Underbid)",
    xaxis_title="Quoted Minus Actual Labor Value ($)", yaxis_title="Number of Jobs",
    height=420, legend=dict(orientation="h", y=-0.2),
    margin=dict(t=55, b=80, l=55, r=25),
)

q65_pipe = models["GBR Quantile (q=0.65)"]
feat_names = q65_pipe.named_steps["prep"].get_feature_names_out()
clean_names = [f.replace("num__", "").replace("cat__service_type_", "service: ") for f in feat_names]
importances = q65_pipe.named_steps["reg"].feature_importances_
imp_df = pd.DataFrame({"feature": clean_names, "importance": importances}).sort_values("importance", ascending=True)

fig3 = go.Figure(go.Bar(
    x=imp_df["importance"] * 100, y=imp_df["feature"], orientation="h",
    marker_color="#3B6E8C", hovertemplate="%{y}: %{x:.1f}%<extra></extra>",
))
fig3.update_layout(
    template="plotly_white", title="Drivers of Job Duration (Quantile GBR Feature Importance)",
    xaxis_title="Relative Importance (%)", yaxis_title="",
    height=420, margin=dict(t=55, b=50, l=180, r=25),
)

# ------------------------------------------------------------------
# 5. Export Single Self-Contained index.html with Live Calculator
# ------------------------------------------------------------------
html_template = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Predictive Pricing &amp; Labor Demand Model — Lawn Care Operations</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #FAF9F6; color: #1E293B; margin: 0; padding: 40px 20px; line-height: 1.65; }
  .container { max-width: 980px; margin: 0 auto; background: #FFFFFF; padding: 48px; border-radius: 12px; border: 1px solid #E5E7EB; }
  h1 { font-size: 1.9rem; font-weight: 700; margin-top: 0; letter-spacing: -0.02em; }
  h2 { font-size: 1.25rem; margin-top: 40px; border-bottom: 1px solid #E5E7EB; padding-bottom: 8px; }
  .subtitle { color: #64748B; font-size: 1rem; margin-bottom: 24px; }
  .formula { background: #F8FAFC; border-left: 3px solid #2D6A4F; padding: 14px 18px; font-family: ui-monospace, SFMono-Regular, monospace; font-size: 0.9rem; margin: 18px 0 28px; }
  table { width: 100%; border-collapse: collapse; margin: 20px 0 32px; font-size: 0.95rem; }
  th, td { text-align: left; padding: 12px 14px; border-bottom: 1px solid #E5E7EB; }
  th { background: #F8FAFC; color: #475569; font-weight: 600; }
  .chart-box { margin: 28px 0; }

  /* Interactive Calculator Styles */
  .calc-wrapper { display: grid; grid-template-columns: 1.15fr 1fr; gap: 28px; background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px; padding: 24px; margin: 20px 0 32px; }
  @media (max-width: 760px) { .calc-wrapper { grid-template-columns: 1fr; } }
  .control-group { margin-bottom: 16px; }
  .control-header { display: flex; justify-content: space-between; font-size: 0.9rem; font-weight: 600; margin-bottom: 6px; color: #334155; }
  .control-val { color: #2D6A4F; font-family: ui-monospace, SFMono-Regular, monospace; }
  select, input[type="range"] { width: 100%; accent-color: #2D6A4F; cursor: pointer; }
  select { padding: 9px 12px; border-radius: 6px; border: 1px solid #CBD5E1; background: #FFFFFF; font-size: 0.92rem; color: #1E293B; }
  .output-panel { display: flex; flex-direction: column; gap: 14px; }
  .kpi-card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 16px 18px; }
  .kpi-card.primary { border-left: 4px solid #2D6A4F; }
  .kpi-label { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 600; }
  .kpi-value { font-size: 1.85rem; font-weight: 700; color: #0F172A; margin: 4px 0 2px; }
  .kpi-sub { font-size: 0.85rem; color: #475569; }
  .kpi-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .breakdown { font-size: 0.86rem; color: #475569; background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 14px 16px; }
  .breakdown-row { display: flex; justify-content: space-between; padding: 3px 0; }
  .breakdown-row.total { border-top: 1px solid #E2E8F0; margin-top: 6px; padding-top: 8px; font-weight: 700; color: #0F172A; }
</style>
</head>
<body>
<div class="container">
  <h1>Predictive Labor Demand &amp; Asymmetric Pricing Model</h1>
  <p class="subtitle">Quantile Gradient Boosting for Commercial Lawn Maintenance &amp; Seasonal Leaf Extraction (N = 1,200 Simulated Jobs)</p>

  <div class="formula">
    Quote = (Predicted_Man_Hours × $75/hr) + Estimated_Disposal_Fee + $25_Mobilization_Fee
  </div>

  <h2>1. Live Interactive Quote &amp; Labor Estimator</h2>
  <p>Adjust property parameters below to run the exact trained Gradient Boosted Trees models (&tau; = 0.50 mean vs. &tau; = 0.65 protected quantile) directly in your browser.</p>

  <div class="calc-wrapper">
    <div class="controls-panel">
      <div class="control-group">
        <div class="control-header"><label for="serviceType">Service Type</label></div>
        <select id="serviceType">
          <option value="standard_mow">Standard Mow (Mulch / Side-Discharge)</option>
          <option value="bagged_mow">Premium Bagged-Grass Mowing</option>
          <option value="leaf_cleanup">Full Fall Leaf Cleanup (Vacuum)</option>
          <option value="cleanup_plus_mow" selected>Leaf Cleanup + Final Mow</option>
        </select>
      </div>

      <div class="control-group">
        <div class="control-header">
          <label for="turfSqft">Turf Area</label>
          <span class="control-val" id="turfSqftVal">10,000 sq ft</span>
        </div>
        <input type="range" id="turfSqft" min="2000" max="40000" step="500" value="10000">
      </div>

      <div class="control-group">
        <div class="control-header">
          <label for="canopyPct">Tree Canopy Cover</label>
          <span class="control-val" id="canopyPctVal">45%</span>
        </div>
        <input type="range" id="canopyPct" min="0" max="95" step="5" value="45">
      </div>

      <div class="control-group">
        <div class="control-header">
          <label for="obstacleScore">Obstacle &amp; Friction Score (1–5)</label>
          <span class="control-val" id="obstacleScoreVal">3 / 5</span>
        </div>
        <input type="range" id="obstacleScore" min="1" max="5" step="1" value="3">
      </div>

      <div class="control-group">
        <div class="control-header">
          <label for="precipIn">7-Day Rainfall</label>
          <span class="control-val" id="precipInVal">0.8 in</span>
        </div>
        <input type="range" id="precipIn" min="0" max="4.0" step="0.1" value="0.8">
      </div>

      <div class="control-group">
        <div class="control-header">
          <label for="bedCount">Landscape Beds</label>
          <span class="control-val" id="bedCountVal">4 beds</span>
        </div>
        <input type="range" id="bedCount" min="0" max="15" step="1" value="4">
      </div>

      <div class="control-group" style="margin-bottom:0;">
        <div class="control-header"><label for="crewSize">Crew Size</label></div>
        <select id="crewSize">
          <option value="2">2-Person Crew</option>
          <option value="3" selected>3-Person Crew</option>
        </select>
      </div>
    </div>

    <div class="output-panel">
      <div class="kpi-card primary">
        <div class="kpi-label">Recommended Protected Quote (&tau; = 0.65)</div>
        <div class="kpi-value" id="outQuoteQ65">$0</div>
        <div class="kpi-sub" id="outBufferSub">Includes $0 asymmetric underbid buffer over mean</div>
      </div>

      <div class="kpi-grid">
        <div class="kpi-card">
          <div class="kpi-label">Labor (Man-Hours)</div>
          <div class="kpi-value" style="font-size:1.45rem;" id="outHoursQ65">0.00 hrs</div>
          <div class="kpi-sub" id="outHoursQ50">Mean: 0.00 hrs</div>
        </div>
        <div class="kpi-card">
          <div class="kpi-label">On-Site Duration</div>
          <div class="kpi-value" style="font-size:1.45rem;" id="outDuration">0m</div>
          <div class="kpi-sub" id="outCrewLabel">3-person crew</div>
        </div>
      </div>

      <div class="breakdown">
        <div class="breakdown-row"><span>Labor Charge ($75/man-hr)</span><span id="bkLabor">$0</span></div>
        <div class="breakdown-row"><span>Estimated Disposal &amp; Deadhead</span><span id="bkDisposal">$0</span></div>
        <div class="breakdown-row"><span>Fixed Mobilization Fee</span><span>$25</span></div>
        <div class="breakdown-row total"><span>Total Recommended Quote</span><span id="bkTotal">$0</span></div>
      </div>
    </div>
  </div>

  <h2>2. Out-of-Sample Model Performance</h2>
  <table>
    <thead>
      <tr><th>Model</th><th>MAE (Man-Hrs)</th><th>RMSE ($)</th><th>Severe Underbid (&gt;20%)</th><th>Margin Realization</th></tr>
    </thead>
    <tbody>
      __METRICS_ROWS__
    </tbody>
  </table>

  <h2>3. Forecast Calibration &amp; Underbid Boundary</h2>
  <p>Points above the dotted terracotta line represent severe underbids where actual crew time exceeded quoted labor by more than 20%. Training with pinball loss (&tau; = 0.65) pulls predictions rightward to protect margin on high-variance leaf cleanups.</p>
  <div class="chart-box">__FIG1__</div>

  <h2>4. Asymmetric Dollar Error Distribution</h2>
  <div class="chart-box">__FIG2__</div>

  <h2>5. Operational Drivers of Labor Time</h2>
  <div class="chart-box">__FIG3__</div>
</div>

<script>
const MODELS = __MODELS_JSON__;
const HOURLY_RATE = 75.0;
const MOBILIZATION_FEE = 25.0;

function predictGBR(model, serviceType, numValues) {
  const x = [];
  for (let i = 0; i < model.cats.length; i++) {
    x.push(serviceType === model.cats[i] ? 1.0 : 0.0);
  }
  for (let i = 0; i < numValues.length; i++) {
    x.push((numValues[i] - model.mean[i]) / model.scale[i]);
  }
  let pred = model.init;
  for (let t = 0; t < model.trees.length; t++) {
    const tr = model.trees[t];
    let node = 0;
    while (tr.l[node] !== -1) {
      node = (x[tr.f[node]] <= tr.t[node]) ? tr.l[node] : tr.r[node];
    }
    pred += model.lr * tr.v[node];
  }
  return Math.max(0.5, pred);
}

function formatDuration(hours) {
  const totalMins = Math.round(hours * 60);
  const h = Math.floor(totalMins / 60);
  const m = totalMins % 60;
  return h > 0 ? `${h}h ${m}m` : `${m}m`;
}

function updateCalculator() {
  const service = document.getElementById("serviceType").value;
  const sqft = parseFloat(document.getElementById("turfSqft").value);
  const canopy = parseFloat(document.getElementById("canopyPct").value) / 100.0;
  const obstacles = parseFloat(document.getElementById("obstacleScore").value);
  const precip = parseFloat(document.getElementById("precipIn").value);
  const beds = parseFloat(document.getElementById("bedCount").value);
  const crew = parseInt(document.getElementById("crewSize").value, 10);

  document.getElementById("turfSqftVal").textContent = `${sqft.toLocaleString()} sq ft`;
  document.getElementById("canopyPctVal").textContent = `${Math.round(canopy * 100)}%`;
  document.getElementById("obstacleScoreVal").textContent = `${obstacles} / 5`;
  document.getElementById("precipInVal").textContent = `${precip.toFixed(1)} in`;
  document.getElementById("bedCountVal").textContent = `${beds} beds`;

  const numVals = [sqft, canopy, beds, obstacles, 65.0, 14.0, precip, 24.0];

  const hrsQ50 = predictGBR(MODELS.q50, service, numVals);
  const hrsQ65 = Math.max(hrsQ50, predictGBR(MODELS.q65, service, numVals));

  let disposalFee = 0;
  if (service === "bagged_mow") {
    disposalFee = Math.round(12 + (sqft / 10000) * 14);
  } else if (service === "leaf_cleanup" || service === "cleanup_plus_mow") {
    const trailerFill = Math.min(1.5, (sqft / 12000) * (0.25 + canopy) * (1 + 0.1 * precip));
    disposalFee = Math.round(trailerFill * 65);
  }

  const laborQ65 = Math.round(hrsQ65 * HOURLY_RATE);
  const laborQ50 = Math.round(hrsQ50 * HOURLY_RATE);
  const totalQ65 = laborQ65 + disposalFee + MOBILIZATION_FEE;
  const bufferUsd = Math.max(0, laborQ65 - laborQ50);

  document.getElementById("outQuoteQ65").textContent = `$${totalQ65.toLocaleString()}`;
  document.getElementById("outBufferSub").textContent = `Includes +$${bufferUsd} quantile safety buffer over mean ($${(laborQ50 + disposalFee + MOBILIZATION_FEE).toLocaleString()})`;
  document.getElementById("outHoursQ65").textContent = `${hrsQ65.toFixed(2)} hrs`;
  document.getElementById("outHoursQ50").textContent = `Mean (q=0.50): ${hrsQ50.toFixed(2)} hrs`;
  document.getElementById("outDuration").textContent = formatDuration(hrsQ65 / crew);
  document.getElementById("outCrewLabel").textContent = `${crew}-person crew on site`;

  document.getElementById("bkLabor").textContent = `$${laborQ65.toLocaleString()}`;
  document.getElementById("bkDisposal").textContent = `$${disposalFee.toLocaleString()}`;
  document.getElementById("bkTotal").textContent = `$${totalQ65.toLocaleString()}`;
}

["serviceType", "turfSqft", "canopyPct", "obstacleScore", "precipIn", "bedCount", "crewSize"]
  .forEach(id => document.getElementById(id).addEventListener("input", updateCalculator));

updateCalculator();
</script>
</body>
</html>
"""

html_report = (
    html_template
    .replace("__METRICS_ROWS__", "".join(metrics_rows))
    .replace("__FIG1__", pio.to_html(fig1, full_html=False, include_plotlyjs="cdn"))
    .replace("__FIG2__", pio.to_html(fig2, full_html=False, include_plotlyjs=False))
    .replace("__FIG3__", pio.to_html(fig3, full_html=False, include_plotlyjs=False))
    .replace("__MODELS_JSON__", models_json)
)

with open("index.html", "w", encoding="utf-8") as f:
    f.write(html_report)

print("Successfully generated index.html with embedded live quote calculator.")