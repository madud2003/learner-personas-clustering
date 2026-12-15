# Duolingo Learner Personas: Behavioral Clustering & Product Strategy

Segmenting 6,000 Duolingo learners over a 90-day activity window into distinct, actionable behavioral personas so the growth and product teams can replace one-size-fits-all nudges with targeted interventions.

---

## Executive Summary

- **Key Finding:** Behind aggregate engagement averages, Duolingo's learner base falls into **5 distinct human behavioral personas** plus a small set of **31 automated / bot-like accounts** (`0.52%`) that should be excluded from growth campaigns and leaderboard competitions.
- **Method Consensus:** After isolating the 31 anomalous accounts, applying `np.log1p` to skewed count/duration/recency features, and standardizing 10 non-redundant behavioral metrics, **K-Means (`k = 5`)**, **Gaussian Mixture Models (`ARI = 0.920`)**, and **Ward Hierarchical Clustering (`ARI = 0.841`)** converge on the same five segments, with **0.995 mean ARI** across 80% bootstrap subsamples.
- **Strong External Validation:** Even though `subscription` and `notifications_enabled` were held out of clustering, Super conversion spans from **41.4%** among *Competitive Power Learners* down to **7.4%** among *Casual Drifters* (where **65.7%** have notifications turned off).

---

## 1. Exploratory Data Analysis & Data Quality

Inspecting [`learners.csv`](learners.csv) (`6,000` learners × `18` columns) reveals four key properties that directly shape our preprocessing pipeline:

1. **Missing Values (`avg_session_minutes`):** Exactly `93` rows (`1.55%`) are missing `avg_session_minutes`; all other 17 columns have zero nulls. Missing rows exhibit comparable activity medians (`days_active_last_30`: `16` vs `13`; `lessons_completed_90d`: `163` vs `146`), consistent with sporadic telemetry dropouts.
2. **Severe Right Skew:** Volume, duration, streak, and recency variables span several orders of magnitude:
   - `sessions_per_week`: median `3.7`, max `232.7` (`skew = 6.68`)
   - `xp_earned_90d`: median `3,025`, max `150,369` (`skew = 6.37`)
   - `lessons_completed_90d`: median `146`, max `10,151` (`skew = 6.23`)
   - `days_since_last_active`: median `4`, max `535` (`skew = 5.94`)
   - `avg_session_minutes`: median `11.2`, max `564.0` (`skew = 4.47`)
   - `longest_streak_days`: median `14`, max `3,169` (`skew = 4.11`)

![Skewness Before and After log1p Transformation](charts/01_distributions_and_skew.png)

3. **Collinearity & Uncorrelated Noise:**
   - `xp_earned_90d` and `lessons_completed_90d` have a Pearson correlation of **`r = 0.97`** (`0.92` on `log1p` scale). Including both double-weights raw lesson volume in Euclidean distance and creates near-singular covariances in GMMs.
   - `courses_active` has near-zero correlation (`|r| <= 0.023`) with every behavioral feature. Including it introduces pure noise that causes `k = 6` to split *Casual Drifters* arbitrarily by course count (`1` vs `2` courses).

![Behavioral Feature Correlations](charts/02_correlation_heatmap.png)

4. **Non-Human / Bot-Like Accounts (`n = 31`):**
   A sharply separated group of **31 accounts (`0.52%`)** exhibits activity no human learner sustains:
   - `sessions_per_week`: **`120.9` – `192.0`** (median `155.6`, ~22 sessions every day)
   - `avg_session_minutes`: **`1.0` – `1.9` minutes** (median `1.5` min micro-bursts)
   - `lessons_completed_90d`: **`4,147` – `8,924`** (median `5,861`, ~65 lessons/day for 90 days)
   - `xp_earned_90d`: **`86,258` – `149,559`** (median `114,431` XP)

![Detection of Non-Human / Bot-Like Accounts](charts/03_anomaly_detection.png)

---

## 2. Feature Preparation & Preprocessing Rationale

| Step | Decision | Why |
| :--- | :--- | :--- |
| **1. Outlier / Bot Isolation** | Set aside the `31` accounts matching `sessions_per_week >= 120`, `avg_session_minutes <= 2.0`, and `lessons_completed_90d >= 4000` into their own `Anomalous / Bot-Like Accounts` label. | Prevents extreme scripted accounts from inflating `StandardScaler` variance and pulling K-Means centroids toward artificial XP-farming tails. |
| **2. Feature Selection** | Cluster on **10 behavioral features** (`days_active_last_30`, `sessions_per_week`, `avg_session_minutes`, `longest_streak_days`, `lessons_completed_90d`, `share_sessions_weekend`, `share_sessions_morning`, `leaderboard_weeks_joined`, `share_lessons_new_content`, `days_since_last_active`). | Drops `courses_active` (uncorrelated noise, `|r| <= 0.023`) and `xp_earned_90d` (`r = 0.97` collinear with `lessons_completed_90d`), and holds out `subscription`, `notifications_enabled`, `platform`, and `country` for external validation. |
| **3. Log Transform (`np.log1p`)** | Apply `np.log1p` to the 5 skewed count/duration/recency columns (`sessions_per_week`, `avg_session_minutes`, `longest_streak_days`, `lessons_completed_90d`, `days_since_last_active`). | Compresses heavy right tails (skew drops from `4.1–6.7` to `[-0.20, 0.68]`) so proportional differences matter rather than raw tail extremes. |
| **4. Standardization** | Apply `StandardScaler` (`mean = 0`, `std = 1`) to all 10 features. | Puts bounded ratios (`0`–`1`), 30-day counts (`0`–`30`), leaderboard weeks (`0`–`13`), and log-volume features on equal footing. |
| **5. Missing Imputation** | Impute the `93` missing `avg_session_minutes` values using `KNNImputer(n_neighbors=10)` in standardized log-space. | Uses each learner's 10 closest behavioral peers rather than a global constant; agrees closely with simple median imputation (`ARI = 0.9944`). |

---

## 3. Selecting `k = 5` & Comparing Clustering Algorithms

### Choosing `k` (Elbow Method, Silhouette, and GMM BIC)

Evaluating `k = 2..10` on the `5,969` human learners points unambiguously to **`k = 5`**:
- **Elbow Method:** Inertia drops steeply from `k = 4` to `k = 5` (`30,476.8 -> 27,185.4`, a `3,291.4` reduction), then flattens abruptly at `k = 6` (`27,185.4 -> 26,237.0`, only `948.4`).
- **Silhouette Score:** Forms a local peak at **`k = 5` (`0.2321`)**, up from `0.2205` at `k = 4`, before dropping sharply to `0.1962` at `k = 6`.
- **GMM BIC (Tied Covariance):** Drops by `2,108.6` from `k = 4 -> 5` (`138,960.9 -> 136,852.3`) and flattens immediately afterward (`136,736.8` at `k = 6`).
- **Bootstrap Stability:** Across 10 random 80% subsamples, K-Means (`k = 5`) achieves **`0.9952` mean ARI** (`min = 0.9939`).

![Model Selection Across k = 2 to 10](charts/04_k_selection_elbow_silhouette.png)

### Method Comparison (`k = 5`)

| Method | Silhouette Score | Calinski-Harabasz | Davies-Bouldin | ARI vs. K-Means |
| :--- | :---: | :---: | :---: | :---: |
| **K-Means (`k = 5`)** *(Selected)* | **0.2321** | **1,779.6** | 1.548 | **1.0000** |
| **Gaussian Mixture Model (Tied Covariance)** | 0.2325 | 1,760.0 | **1.529** | **0.9196** |
| **Agglomerative Hierarchical (Ward)** | 0.2180 | 1,674.9 | 1.589 | **0.8412** |
| **Gaussian Mixture Model (Full Covariance)** | 0.1589 | 1,457.3 | 2.600 | **0.7121** |

All three clustering families recover the same underlying persona structure (`ARI = 0.84–0.92` for Ward and GMM-Tied). We use **K-Means (`k = 5`)** for final human assignment because it produces the sharpest cluster separation (`Calinski-Harabasz = 1,779.6`) with deterministic, clean Voronoi boundaries.

![Clustering Agreement in 2D PCA Space](charts/05_method_comparison_pca.png)

---

## 4. Learner Persona Profiles

*(Values below show **medians** for behavioral metrics and **% rates** for `Super` subscription and notifications enabled.)*

| Persona | Size (`n`, `%`) | Days Active (30d) | Sessions / Wk | Session Min | Streak (d) | Lessons (90d) | XP (90d) | Weekend Share | Morning Share | Leaderboard Wks | New Content Share | Days Since Active | Super % | Notifs On % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Morning Habit Builders** | 1,659 (`27.65%`) | **26** | 8.4 | 6.5 | **199** | 243 | 4,327 | 0.30 | **0.63** | 2 | 0.56 | **1** | 25.0% | **76.6%** |
| **Casual Drifters** | 1,629 (`27.15%`) | 5 | **1.2** | **5.0** | **3** | **19** | **640** | 0.40 | 0.40 | **0** | 0.64 | 10 | **7.4%** | **34.3%** |
| **Weekend Bingers** | 937 (`15.62%`) | 8 | 2.6 | **45.8** | 5 | 101 | 2,218 | **0.82** | 0.23 | 1 | 0.68 | 3 | 8.2% | **76.6%** |
| **Competitive Power Learners** | 877 (`14.62%`) | 25 | **13.6** | 18.7 | 110 | **684** | **13,039** | 0.33 | 0.36 | **10** | **0.47** | **1** | **41.4%** | 72.5% |
| **Pre-Trip Crammers** | 867 (`14.45%`) | **3** | 2.4 | 34.0 | 11 | 228 | 4,296 | 0.32 | 0.36 | 2 | **0.87** | **30** | 8.5% | 73.0% |
| **Anomalous / Bot-Like Accounts** | 31 (`0.52%`) | 11 | **155.6** | **1.5** | 13 | **5,861** | **114,431** | 0.48 | 0.36 | 1 | 0.67 | 4 | 9.7% | 64.5% |

![Persona Behavioral Signatures](charts/06_persona_profiles_heatmap.png)

### What Sets Each Persona Apart
1. **Morning Habit Builders (`27.65%`):** High-consistency daily commuters/early risers—active `26/30` days with quick `6.5`-minute sessions, `63%` before noon, and `199`-day median streaks.
2. **Casual Drifters (`27.15%`):** Low-intensity dabblers (`1.2` sessions/week, `19` lessons in 90 days, `0` leaderboard weeks) who largely lack reminder opt-in (`34.3%` notifications on vs `73%–77%` elsewhere).
3. **Weekend Bingers (`15.62%`):** Deep-focus weekend learners (`82%` of sessions on Saturday/Sunday, `45.8`-minute median sessions) whose streaks remain short (`5` days) because weekday inactivity resets traditional daily streaks.
4. **Competitive Power Learners (`14.62%`):** Duolingo's most engaged and monetized cohort (`41.4%` Super subscribers), joining `10` of `13` weekly leaderboards and balancing review (`53%` review lessons) with high volume (`684` lessons, `13,039` XP).
5. **Pre-Trip Crammers (`14.45%`):** High-urgency sprint learners who completed `228` lessons in `34`-minute sessions focused heavily on new material (`87%` new content), then dropped off (`30` median days since last active).
6. **Anomalous / Bot-Like Accounts (`0.52%`):** Automated XP/lesson farming scripts (`155.6` sessions/week at `1.5` min/session, `5,861` lessons in 90 days) skewing leaderboards and aggregate averages.

---

## 5. Product Recommendations & Test Metrics

| Persona | Recommended Product Action | Primary Metric to Test | Guardrail / Secondary Metric |
| :--- | :--- | :--- | :--- |
| **Morning Habit Builders** | **Morning Quick-Review Widget & Streak Milestone Perks:** Trigger a single 6–8 AM reminder tailored to their preferred morning window and unlock free Streak Freezes at 30/100/200-day milestones. | **D30 Retention Rate** (and streak-save recovery rate) | Unsubscribe / notification mute rate |
| **Casual Drifters** | **Post-Lesson Low-Friction Notification Opt-In + 3-Day Micro-Goal:** Prompt opt-in immediately after a completed lesson (targeting the 65.7% without reminders) paired with an achievable 3-day starter streak. | **Push Notification Opt-In Conversion** & **D14 Active Days** | 7-day app uninstall / churn rate |
| **Weekend Bingers** | **"Weekend Streak" Mode & Saturday Morning Digest:** Offer an opt-in 2-day/week Weekend Goal (immune to Mon–Fri streak resets) and replace daily weekday pings with a Saturday 9 AM "Weekend Marathon" challenge. | **Week-over-Week Weekend Return Rate** | Lessons completed per active weekend |
| **Competitive Power Learners** | **Tournament Tiers & Super Annual/Family Upsell:** Introduce Diamond Tournament badge tiers and target the 58.6% free users in this cohort with Super Family or Annual promos highlighting unlimited Legendary/review XP. | **Free-to-Super Conversion Rate** (and Annual Plan mix) | Weekly leaderboard retention (`weeks_joined`) |
| **Pre-Trip Crammers** | **"Maintenance / Phrasebook Mode" at Day-7 Drop-off:** Detect rapid new-content velocity followed by 7 days of inactivity, then offer a 2-minute/day "Keep Your Travel Skills Fresh" spaced-repetition review track. | **D30–D60 Post-Sprint Reactivation Rate** | Lesson completion rate of reactivated users |
| **Anomalous / Bot-Like Accounts** | **Leaderboard Quarantine & Bot Verification:** Exclude from weekly leaderboards, XP-rewarded promos, and CRM/experiment cohorts; route to Trust & Safety rate-limiting / challenge checks. | **% of Weekly Leaderboard Top-3 Spots Held by Verified Humans** | False-positive appeal / support ticket rate |

---

## 6. Repository Structure & Reproducibility

```text
├── learners.csv                              # Input dataset (6,000 learners, 18 columns)
├── clusters.csv                              # Output assignments (learner_id, cluster) for all 6,000 learners
├── src/
│   ├── cluster_learners.py                   # End-to-end clustering, evaluation, profiling & chart pipeline
│   └── build_notebook.py                     # Script that constructs the analysis notebook
├── notebooks/
│   └── learner_personas_clustering.ipynb     # Executed walkthrough notebook with code, plots & rationale
├── charts/                                   # Supporting PNG figures embedded in this README
├── outputs/                                  # Exported metric & profile summary CSVs
├── requirements.txt
└── README.md
```

### Run Locally

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python src/cluster_learners.py
```

This regenerates `clusters.csv`, `outputs/*.csv`, and all charts in `charts/`.
