# NYC Fire Emergency Response Optimization

**A data-driven analysis using statistical modeling, machine learning, and geographic clustering**

An end-to-end undergraduate data science project investigating historical fire emergency response performance in New York City. The project combines exploratory data analysis, hypothesis testing, predictive modeling, geographic clustering, and hypothetical improvement scenarios to identify priorities for further operational investigation.

> **Research prototype:** This project is not an official FDNY system, a live emergency response service, or a validated dispatch decision tool.

## Project overview

Emergency response times vary across locations, reporting channels, and periods of the day. This research examines those differences using publicly available FDNY incident dispatch records, evaluates how well historical information predicts response duration, and identifies geographic areas that warrant further investigation.

| Research at a glance | Result |
| --- | ---: |
| Raw historical records scanned | 12,264,593 |
| Fire records within the selected scope | 151,612 |
| Cleaned fire incidents analyzed | 141,198 |
| Research period | 2022–2025 |
| Supervised regression algorithms | 4 |
| Unsupervised clustering algorithms | 1 |
| ZIP codes included in historical clustering | 167 |
| Selected regression model | Multiple Linear Regression |
| Final test MAE | 62.65 seconds |
| Test MAE improvement over median baseline | 12.51% |

## Research report and highlights

**[Read the full research report (PDF)](reports/FDNY_Research_Report.pdf)** · [Editable Word report](reports/FDNY_Research_Report.docx) · [Executive summary (PDF)](reports/FDNY_Executive_Summary.pdf)

The report brings together the research methodology, statistical findings, machine learning evaluation, geographic clustering, model interpretation, hypothetical improvement scenarios, and operational recommendations.

![Research overview: cleaned incidents, prediction error, baseline improvement, geographic disparity, delay detection recall, and hypothetical improvements](visualizations/10_research_summary.png)

## Research questions

- How do fire response times differ across boroughs, ZIP codes, fire classifications, and time periods?
- Which recorded response stages account for geographic differences in average response duration?
- How accurately can historical geographic, temporal, and alarm-source information predict response times for later incidents?
- Can geographic clustering identify persistent patterns of longer responses?
- How would assumed reductions in post-activation duration change historical response outcomes?

## Data source and scope

**Source:** [FDNY Fire Incident Dispatch Data — NYC Open Data](https://data.cityofnewyork.us/d/8m42-w767)

The project uses a locally downloaded CSV snapshot rather than a live API. The original snapshot contained records dated from 2005 through 2026. The analysis focuses on 2022–2025, excluding the potentially incomplete 2026 period.

The retained records include structural and nonstructural fires with valid, positive recorded incident response times and a first-on-scene timestamp. The cleaning process converts timestamps and numeric strings, checks incident identifiers, and separates excluded or unresolved records. A total of 10,414 scoped records were excluded by the response validity criteria.

The final dataset contains 92,883 structural fires and 48,315 nonstructural fires. The overall average recorded response time was 284.22 seconds (approximately 4 minutes and 44 seconds).

The target variable is `INCIDENT_RESPONSE_SECONDS_QY`, measured in seconds. It represents the recorded incident response duration, not necessarily the entire interval from an initial 911 call to arrival.

A **long response** is defined for this research as a recorded duration of at least 394 seconds (6 minutes and 34 seconds), based on the 90th percentile of the 2022–2023 training data. This is an analytical threshold, not an official FDNY performance standard.

## Methodology

| Stage | Approach |
| --- | --- |
| Data understanding | Inspect schema, missing values, data types, and identifiers |
| Data cleaning | Process the large CSV in chunks and validate incident records |
| Exploratory analysis | Examine geographic, temporal, and fire-category patterns |
| Statistical analysis | Kruskal–Wallis test, Welch's t-tests, Pearson and Spearman correlations |
| Feature engineering | Construct time features and normalize categorical values |
| Predictive modeling | Linear Regression, Decision Tree, Random Forest, Gradient Boosting |
| Geographic clustering | K-Means, standardization, elbow method, silhouette evaluation |
| Final evaluation | Chronological testing, residuals, geographic errors, delay detection |
| Model interpretation | Individual and grouped permutation importance, calibration |
| Prescriptive analysis | Geographic priorities and hypothetical response improvement scenarios |

### Predictive features

The regression models use six input variables:

| Feature | Description |
| --- | --- |
| `INCIDENT_BOROUGH` | Incident borough |
| `ZIPCODE` | Incident ZIP code, treated as a category |
| `ALARM_SOURCE_DESCRIPTION_TX` | Recorded alarm source |
| `MONTH` | Month of the incident |
| `HOUR` | Hour of the incident |
| `DAY_OF_WEEK` | Day of the week |

All six variables are one-hot encoded inside scikit-learn pipelines. Encoders are fitted only on the training data. Actual travel times, arrival timestamps, assignment and activation durations, resource counts, and other retrospectively determined information are excluded from predictive inputs to reduce data leakage. The availability of geographic and alarm-source fields at incident creation would require confirmation for an operational implementation.

### Chronological evaluation

| Dataset | Period | Incidents | Purpose |
| --- | --- | ---: | --- |
| Training | 2022–2023 | 68,143 | Fit models and encoders |
| Validation | 2024 | 35,855 | Select model configurations by MAE |
| Testing | 2025 | 37,200 | Evaluate frozen regression models |

The split contains no overlapping incident identifiers. The 2025 records were not used for model fitting or hyperparameter tuning, but they had been examined in the initial exploratory analysis; the test period is therefore not a completely untouched research sample.

## Results

### 1. Historical response patterns

- Queens and Brooklyn differed by approximately 48 seconds in their average recorded response durations.
- Nonstructural fires averaged approximately 32 seconds longer than structural fires.
- In 2025, early morning incidents (04:00–07:59) averaged 313.00 seconds compared with 272.15 seconds during evening hours (18:00–21:59).
- The aggregate hourly correlation between fire incident counts and response duration was negative. Fire counts are not a measure of total FDNY workload, and this association does not establish a causal effect of demand.

![Mean fire response time by borough, 2022–2025](visualizations/01_borough_response_times.png)

Additional figures: [Annual response trends](visualizations/02_annual_response_trends.png) · [Hourly response patterns](visualizations/03_hourly_response_patterns.png).

### 2. Regression model performance

All models were evaluated on the same 37,200 incidents from 2025. Lower MAE and RMSE are better; higher R² is better.

| Model | 2024 validation MAE (s) | 2025 test MAE (s) | Test RMSE (s) | Test R² |
| --- | ---: | ---: | ---: | ---: |
| **Multiple Linear Regression** | **64.31** | **62.65** | **94.73** | **0.1527** |
| Gradient Boosting | 64.79 | 62.85 | 94.84 | 0.1507 |
| Random Forest | 65.02 | 63.13 | 95.10 | 0.1461 |
| Decision Tree | 65.79 | 63.85 | 95.71 | 0.1352 |
| Median baseline | 73.86 | 71.61 | 104.21 | −0.0254 |
| Mean baseline | 74.20 | 71.90 | 102.97 | −0.0012 |

Linear Regression was selected on validation MAE and also achieved the lowest testing MAE. Its test MAE was 12.51% lower than the training-median baseline's error. This is an improvement in **prediction error**, not a measured reduction in emergency response time.

The selected model explains approximately 15.27% of the variation in testing response times. Although 60.94% of predictions were within 60 seconds of actual durations, extreme responses remained difficult to predict. Of 4,000 long responses in 2025, only 69 were identified using the 394-second threshold applied to Linear Regression predictions (1.73% recall).

The model is more informative for historical group-level analysis than for individual emergency warnings. Its outputs should not be used independently for dispatch or emergency prioritization.

![Comparison of regression model performance on the 2024 validation and 2025 testing datasets](visualizations/04_model_performance.png)

### 3. Geographic clustering

K-Means was fitted to ZIP-level historical statistics from 2022–2024. ZIP codes required at least 100 historical fire incidents. The three standardized clustering features were median response duration, long-response rate, and log-transformed incident count.

Among candidate values of K from 2 to 8, two clusters achieved the highest silhouette score (0.4045). The resulting groups have moderate separation and represent similarities in response characteristics, not necessarily geographic proximity.

| Metric | Cluster 0: Longer response | Cluster 1: Shorter response |
| --- | ---: | ---: |
| Historical ZIP codes | 60 | 107 |
| Historical incidents (2022–2024) | 23,824 | 74,426 |
| Historical long-response rate | 18.97% | 7.16% |
| 2025 incidents | 8,263 | 27,083 |
| 2025 average response | 321.11s | 272.01s |
| 2025 long-response rate | 18.99% | 7.64% |

Historical cluster memberships were retained for the 2025 evaluation, rather than refitting K-Means. The longer-response cluster's rate remained approximately 2.49 times the shorter-response cluster's rate in 2025.

Another 1,854 testing incidents could not be matched to the historical clusters. Their long-response rate was 19.47%, highlighting the need to investigate geographic data coverage and the exclusion of low-volume ZIP codes.

![Long-response rates by historical geographic cluster in 2022–2024 and 2025](visualizations/07_cluster_temporal_validation.png)

[View the geographic cluster distribution](visualizations/06_geographic_clusters.png).

### 4. Model interpretation and response stages

Grouped permutation importance ranked geographic information first, alarm source second, and temporal information third across all four regression models. These results measure predictive reliance, not causal effects.

The 2025 timestamp-stage analysis retained 37,146 internally consistent, complete and nonnegative stage records (99.85% of the testing dataset).

| Average timestamp-derived stage | Longer-response cluster | Shorter-response cluster |
| --- | ---: | ---: |
| Incident creation to assignment | 41.23s | 40.66s |
| Assignment to activation | 12.94s | 12.65s |
| Activation to first arrival | 267.73s | 219.51s |

Approximately 48.22 of the 49.08 seconds separating the groups' average timestamp-derived durations occurred after activation (98.25% of the observed gap). This identifies a stage for further investigation, but does not establish that traffic, routing, or any other particular factor caused the difference. The first assignment, activation, and arrival timestamps may refer to different responding units, so the post-activation interval should not be interpreted as verified travel time for a single vehicle.

![Average assignment, activation and post-activation durations by geographic group](visualizations/08_response_stages.png)

[View grouped permutation importance across the four regression models](visualizations/05_feature_importance.png).

### 5. Geographic priorities and improvement scenarios

ZIP code 11360 had the highest long-response rate among eligible Cluster 0 ZIP codes in 2025 (54.10%, or 33 of 61 incidents). ZIP code 10467 had the largest number of long responses in that comparison (108 of 530 incidents). Both rate and incident volume should be considered, with attention to uncertainty in smaller samples and to incidents outside the priority cluster.

A sensitivity analysis applied hypothetical reductions in post-activation duration to 8,254 validated 2025 incidents in the longer-response cluster, holding other response components constant.

| Assumed post-activation reduction | Mean response (s) | Mean time saved (s) | Long responses | Relative reduction in long responses |
| --- | ---: | ---: | ---: | ---: |
| 0% (recorded baseline) | 321.40 | 0.00 | 1,569 | 0.00% |
| 5% | 308.02 | 13.39 | 1,230 | 21.61% |
| 10% | 294.63 | 26.77 | 912 | 41.87% |
| 15% | 281.24 | 40.16 | 682 | 56.53% |

The scenarios are arithmetic sensitivity analyses of historical records, not forecasts or measured intervention effects. The 10% scenario, for example, results in 657 fewer simulated long responses within the analyzed subset. It does not demonstrate that a real operational intervention could achieve that outcome.

![Hypothetical long-response counts under assumed 0%, 5%, 10% and 15% post-activation reductions](visualizations/09_improvement_scenarios.png)

## Recommendations

| Proposed investigation | Supporting evidence | Evaluation measure |
| --- | --- | --- |
| Station coverage and resource distribution | Persistent geographic disparities | Median, 90th percentile, and long-response rate by ZIP code |
| Routing and accessibility | Most of the geographic duration gap occurs after activation | Verified post-activation duration and coverage |
| Temporal resource readiness | Longer early morning responses | Comparable time-period response metrics |
| Reporting and dispatch procedures | Consistent alarm-source predictive importance | Response durations within comparable incident categories |
| Geographic data quality | High long-response rate among unmatched records | Geographic completeness and match coverage |
| Additional predictive inputs | Very low extreme-delay detection recall | MAE, calibration, precision, and recall on later data |

Additional operational data could include station and responding-unit locations, traffic conditions, weather, concurrent calls, resource availability, road restrictions, and initial incident priority. Controlled operational evaluation would be needed before adopting any intervention, including checks for unintended effects on other areas.

## Technologies

| Tool | Role |
| --- | --- |
| Python | Data processing and analysis |
| pandas, NumPy | Data manipulation and numerical computation |
| Matplotlib, Seaborn | Statistical and model visualizations |
| SciPy | Statistical hypothesis tests and correlations |
| scikit-learn | Preprocessing, regression, clustering, evaluation |
| joblib | Model persistence |
| Jupyter notebooks, VS Code | Development and reproducible analysis |

## Repository structure

```text
FDNY_Response_Analysis/
├── data/
│   ├── raw/                  # Source CSV (local only)
│   │   └── .gitkeep
│   └── processed/            # Generated datasets (local only)
│       └── .gitkeep
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_data_cleaning.ipynb
│   ├── 03_exploratory_analysis.ipynb
│   ├── 04_statistical_analysis.ipynb
│   ├── 05_feature_engineering.ipynb
│   ├── 06_linear_regression.ipynb
│   ├── 07_decision_tree.ipynb
│   ├── 08_random_forest.ipynb
│   ├── 09_gradient_boosting.ipynb
│   ├── 10_kmeans_clustering.ipynb
│   ├── 11_final_model_evaluation.ipynb
│   ├── 12_model_interpretation.ipynb
│   └── 13_recommendations.ipynb
├── models/                   # Generated joblib models (local only)
│   └── .gitkeep
├── reports/
│   ├── FDNY_Research_Report.pdf
│   ├── FDNY_Research_Report.docx
│   ├── FDNY_Executive_Summary.pdf
│   ├── FDNY_Executive_Summary.docx
│   └── ...                   # Aggregate analytical CSV reports
├── src/
│   └── generate_visualizations.py
├── visualizations/
│   ├── 01_borough_response_times.png
│   ├── 02_annual_response_trends.png
│   ├── 03_hourly_response_patterns.png
│   ├── 04_model_performance.png
│   ├── 05_feature_importance.png
│   ├── 06_geographic_clusters.png
│   ├── 07_cluster_temporal_validation.png
│   ├── 08_response_stages.png
│   ├── 09_improvement_scenarios.png
│   └── 10_research_summary.png
├── .gitignore
├── requirements.txt
└── README.md
```

The tree shows the intended publication structure. The raw CSV, processed datasets, serialized models, virtual environment, HTML notebook exports, and individual incident-level prediction and timestamp reports remain local and are excluded through `.gitignore`. The `.gitkeep` files preserve required output directories. Aggregate CSV reports, notebooks, source code, figures, and the research report can be included in the repository.

## Reproduce the analysis

These instructions assume Windows PowerShell and a local copy of the repository containing the notebooks and `requirements.txt`.

### 1. Create the Python environment

Open the project folder in VS Code, then run the following commands from its root directory:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks activation, a process-scoped execution policy can be used for the current terminal session:

```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
.\.venv\Scripts\Activate.ps1
```

### 2. Obtain the dataset

Create the local data and output directories if necessary:

```powershell
New-Item -ItemType Directory -Force -Path data/raw, data/processed, models, reports, visualizations
```

Download the full CSV from [NYC Open Data](https://data.cityofnewyork.us/api/views/8m42-w767/rows.csv?accessType=DOWNLOAD), rename it to `fire_incidents.csv`, and place it at:

```text
data/raw/fire_incidents.csv
```

The original source file was approximately 4.09 GiB. Allow sufficient storage for the download and generated files. NYC Open Data is updated over time; a new download may contain corrections or additional records and may not reproduce the exact reported figures. Exact replication requires the original snapshot and the recorded dependency versions.

To calculate a SHA-256 fingerprint of your local dataset, run:

```powershell
Get-FileHash data/raw/fire_incidents.csv -Algorithm SHA256
```

**Recorded SHA-256 checksum of the local research snapshot** (`data/raw/fire_incidents.csv`):

```text
01841AEF7F34BF791A0F8406555A671F183F1297CC9288932E58BB39D6DD133A
```

The checksum was obtained from the researcher's local file using PowerShell. Compare the checksum of any replacement download against this value before claiming exact replication. A matching checksum identifies byte-for-byte identical content; it does not independently validate the dataset or guarantee that the original snapshot remains available from the live source.

### 3. Run the notebooks

In VS Code, select the `.venv` Python kernel and execute the notebooks in numerical order, using **Run All** and saving each notebook. The notebooks use relative file paths, assuming the working directory is `notebooks/`.

The first notebooks produce cleaned and prepared datasets. Later notebooks train and save models, export evaluation results, interpret the models, and calculate the recommendation scenarios. Do not skip earlier notebooks unless their generated artifacts already exist.

### 4. Generate the standalone visualizations

After all notebooks have been executed, run the following command from the project root with the virtual environment activated:

```powershell
python src/generate_visualizations.py
```

The script reads the exported analytical CSV reports and generates ten 300-DPI PNG figures in `visualizations/`. It does not retrain the models or modify the underlying datasets.

### 5. Inspect the results

Selected generated reports include:

| File in `reports/` | Contents |
| --- | --- |
| `data_cleaning_summary.csv` | Record filtering and data quality |
| `hypothesis_testing_summary.csv` | Statistical test decisions |
| `final_model_comparison.csv` | Validation and testing metrics |
| `final_delay_detection_results.csv` | Threshold-based delay detection |
| `final_cluster_comparison.csv` | Historical and 2025 cluster rates |
| `grouped_permutation_importance.csv` | Predictive reliance by feature group |
| `cluster_response_stages.csv` | Timestamp-derived stage analysis |
| `priority_areas_by_rate.csv` | ZIP-level priority ranking by rate |
| `priority_areas_by_volume.csv` | ZIP-level priority ranking by count |
| `improvement_scenarios.csv` | Hypothetical improvement results |
| `research_recommendations.csv` | Proposed investigations and evaluation measures |

## Visualization gallery

| Figure | Description |
| --- | --- |
| [01 — Borough response times](visualizations/01_borough_response_times.png) | Geographic differences in average response duration |
| [02 — Annual trends](visualizations/02_annual_response_trends.png) | Mean, median and 90th-percentile response duration by year |
| [03 — Hourly patterns](visualizations/03_hourly_response_patterns.png) | Response duration and incident patterns by hour |
| [04 — Model performance](visualizations/04_model_performance.png) | Validation and testing prediction errors |
| [05 — Feature importance](visualizations/05_feature_importance.png) | Grouped permutation importance |
| [06 — Geographic clusters](visualizations/06_geographic_clusters.png) | Distribution of incidents and long responses across historical clusters |
| [07 — Cluster temporal validation](visualizations/07_cluster_temporal_validation.png) | Persistence of long-response rate differences in 2025 |
| [08 — Response stages](visualizations/08_response_stages.png) | Timestamp-derived assignment, activation and post-activation durations |
| [09 — Improvement scenarios](visualizations/09_improvement_scenarios.png) | Hypothetical sensitivity analysis, not measured improvements |
| [10 — Research summary](visualizations/10_research_summary.png) | Key findings and limitations at a glance |

## Research limitations

- The selected fire incidents with valid recorded responses do not represent all emergency calls or all FDNY operations.
- The statistical hypotheses were developed after exploratory analysis. Their tests are exploratory and may be affected by dependence between incidents and unmeasured confounding factors.
- The recorded dispatch-response validity flag was `N` throughout the cleaned dataset. Timestamp-derived stages were checked separately and are not officially validated dispatch performance measures.
- Important factors such as actual travel distance, traffic, staffing, and real-time resource availability are not included in the predictive models.
- The geographic clusters depend on the chosen features, scaling, and minimum incident counts. Five-digit ZIP formatting does not independently verify geographic validity.
- The regression models have limited individual predictive accuracy and extremely low recall for long responses at the evaluated threshold.
- The 2025 test data was previously examined descriptively. Reported results are based on the executed notebook outputs, not independent operational validation.
- Improvement scenarios assume uniform reductions in post-activation duration and do not establish causal effects or actual implementation feasibility.

## Conclusion

This project demonstrates an end-to-end data science workflow for a public-service problem. Multiple Linear Regression provided the best measured predictive performance among the four tested regression models, while K-Means identified persistent geographic response patterns. The combination of statistical analysis, chronological evaluation, interpretation, and sensitivity analysis supports targeted investigation of geographic coverage and post-activation response conditions.

The findings also illustrate why stronger data and operational validation may be more valuable than simply increasing algorithmic complexity.

## Data attribution and licensing

The source data is provided by the New York City Fire Department through NYC Open Data. See the [original dataset page](https://data.cityofnewyork.us/d/8m42-w767) for source documentation and applicable terms. This independent educational research is not affiliated with or endorsed by the FDNY.


The original software and source code developed for this project are
licensed under the [MIT License](LICENSE).

The NYC Open Data source dataset remains subject to its own applicable
terms. The MIT License does not grant ownership of or independently
license the source dataset.

## Research Presentation

- [PowerPoint Presentation](presentation/FDNY_Research_Presentation.pptx)
- [PDF Presentation](presentation/FDNY_Research_Presentation.pdf)
