# Predictive Pricing & Labor Demand Model — Commercial Lawn Care

An end-to-end predictive analytics and asymmetric pricing framework for commercial lawn maintenance and seasonal leaf removal, deployed as a single-file interactive web report on **GitHub Pages**.

**[View Live Interactive Report & Quote Calculator →](https://burningnero.github.io/labor_estimator/)**

---

## Overview

In commercial landscaping—especially high-variance services like fall leaf extraction and premium bagged-grass mowing—profitability depends on accurate **man-hour estimation**. Standard mean-based regression models treat underbidding and overbidding equally, even though underbidding a heavy leaf cleanup erodes crew margins directly.

This project models physical labor demand (`total_man_hours`) using **Quantile Gradient Boosted Trees** ($\tau = 0.65$) to build a data-driven safety buffer into customer quotes, then exports the trained decision trees directly into client-side JavaScript for zero-backend, real-time quoting.

---

## Pricing Methodology

Rather than predicting dollar prices directly (which drift as labor rates and fuel costs change), the model predicts physical crew effort and applies a deterministic pricing layer:

$$\text{Quote} = (\hat{y}_{\tau} \times R_{\text{hourly}}) + C_{\text{disposal}} + F_{\text{mobilization}}$$

Where:
* $\hat{y}_{\tau}$ = Predicted `total_man_hours` ($\text{crew size} \times \text{on-site hours}$) at quantile $\tau = 0.65$
* $R_{\text{hourly}}$ = Target billing rate per man-hour ($75/hr default)
* $C_{\text{disposal}}$ = Estimated green-waste disposal and dump-trailer deadhead cost
* $F_{\text{mobilization}}$ = Fixed per-visit mobilization fee ($25 default)

### Key Predictive Features
* **Property Geometry:** `turf_sqft`, `landscape_bed_count`, `curb_access_distance_ft`, `obstacle_score` (1–5)
* **Service Scope:** `service_type` (`standard_mow`, `bagged_mow`, `leaf_cleanup`, `cleanup_plus_mow`)
* **Environmental & Timing:** `canopy_cover_pct`, `precip_7d_inches`, `wind_gust_max_7d_mph`, `days_since_last_visit`

---

## Asymmetric Quantile Loss Math

To penalize underbidding more heavily than overbidding, the Gradient Boosting Regressor minimizes the **pinball (quantile) loss** function:

$$L_{\tau}(y, \hat{y}) = \max\Big(\tau(y - \hat{y}), \; (\tau - 1)(y - \hat{y})\Big)$$

At $\tau = 0.65$:
* **Underpredictions** ($y > \hat{y}$) incur a slope weight of **$0.65$**.
* **Overpredictions** ($y < \hat{y}$) incur a slope weight of **$0.35$**.

### Out-of-Sample Benchmark ($N = 1,200$ Simulated Jobs)

| Model | MAE (Man-Hrs) | RMSE ($) | Severe Underbid Rate (>20%) | Gross Margin Realization |
|---|---:|---:|---:|---:|
| **Ridge Baseline** | 0.475 | $48.35 | 20.7% | 102.8% |
| **GBR Mean ($\tau = 0.50$)** | 0.321 | $35.49 | 8.7% | 102.2% |
| **GBR Quantile ($\tau = 0.65$)** | 0.343 | $37.64 | **6.7%** | **106.0%** |

---

## Live Calculator Architecture

The entire application—interactive Plotly diagnostics and the live quote estimator—compiles into a single standalone `index.html` file with no backend server or API calls:

1. **Train in Python:** `build_report.py` fits both `GBR Mean (q=0.50)` and `GBR Quantile (q=0.65)` pipelines in `scikit-learn`.
2. **Serialize Trees to JSON:** Each estimator's scaler parameters, one-hot categories, and tree arrays (`feature`, `threshold`, `children_left`, `children_right`, `value`) are exported into compact JSON (~97 KB per model) and embedded directly in `index.html`.
3. **Client-Side Inference:** A lightweight JavaScript traversal loop evaluates all 150 trees in the browser on every slider change, reproducing `scikit-learn` `.predict()` outputs to within $10^{-5}$ man-hours.

---

## Quick Start

### 1. Generate `index.html`
```bash
pip install numpy pandas scikit-learn plotly
python build_report.py
```

### 2. Deploy to GitHub Pages
1. Upload `index.html`, `README.md`, and `build_report.py` to the root of your public GitHub repository.
2. Navigate to **Settings → Pages**.
3. Under **Build and deployment**, set **Source** to **Deploy from a branch**, select `main` and `/ (root)`, and click **Save**.