"""Generate portfolio figures from the FDNY project's aggregate CSV reports.

Run from the project root: python src/generate_visualizations.py
The script reads existing reports; it does not train models or modify datasets.
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # Save figures without opening interactive windows.
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import pandas as pd
import seaborn as sns

# Find project folders relative to this script, not the terminal location.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS = PROJECT_ROOT / "reports"
OUTPUT = PROJECT_ROOT / "visualizations"

# Use a consistent visual style throughout the portfolio.
BLUE = "#245B85"
ORANGE = "#BD682D"
TEAL = "#287D77"
GRAY = "#8594A1"
DARK = "#203348"
MODEL_COLORS = [BLUE, TEAL, ORANGE, "#7B709E"]
MODEL_NAMES = ["Linear Regression", "Gradient Boosting", "Random Forest", "Decision Tree"]

sns.set_theme(style="whitegrid", context="notebook", font_scale=1.05)
plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.labelcolor": DARK,
    "axes.titlecolor": DARK,
    "axes.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.alpha": 0.22,
    "savefig.facecolor": "white",
})


def load_report(filename, index_col=None):
    """Read a previously exported CSV report.

    Parameters:
        filename (str): Report filename inside the reports folder.
        index_col (int or str, optional): Column to use as the index.

    Returns:
        pd.DataFrame: The exported report.
    """
    path = REPORTS / filename
    if not path.is_file():
        raise FileNotFoundError(f"Missing report: {path}. Run the corresponding notebook first.")
    return pd.read_csv(path, index_col=index_col)


def save_figure(fig, filename, note):
    """Save a figure as a 300-DPI PNG with a methodology note.

    Parameters:
        fig: Matplotlib figure to save.
        filename (str): Output PNG filename.
        note (str): Source or interpretation note displayed below the chart.
    """
    fig.text(0.04, 0.025, note, fontsize=9, color="#506070", va="bottom")
    fig.tight_layout(rect=(0.02, 0.09, 0.98, 0.98))
    fig.savefig(OUTPUT / filename, dpi=300, bbox_inches="tight", pad_inches=0.16)
    plt.close(fig)
    print(f"Saved: {filename}")


def plot_boroughs():
    """Compare borough-level mean response times for 2022–2025."""
    data = load_report("borough_summary.csv", index_col=0).sort_values("Mean")
    labels = data.index.to_series().replace({"RICHMOND / STATEN ISLAND": "STATEN ISLAND"}).str.title()
    fig, ax = plt.subplots(figsize=(9, 5.1))
    bars = ax.barh(labels, data["Mean"], color=BLUE)
    ax.bar_label(bars, fmt="%.2f min", padding=5)
    ax.set(xlabel="Mean response time (minutes)", title="Fire response times differ across boroughs")
    ax.set_xlim(0, data["Mean"].max() * 1.23)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "01_borough_response_times.png", "Source: borough_summary.csv | Valid structural and nonstructural fire incidents, 2022–2025.")


def plot_annual_trends():
    """Show annual mean, median and 90th-percentile response times."""
    data = load_report("year_summary.csv", index_col=0).sort_index()
    fig, ax = plt.subplots(figsize=(9, 5.2))
    for column, label, color in [("Mean", "Mean", BLUE), ("Median", "Median", TEAL), ("90th_Percentile", "90th percentile", ORANGE)]:
        ax.plot(data.index, data[column], marker="o", linewidth=2.2, label=label, color=color)
    ax.set(xticks=data.index, ylabel="Response time (minutes)", xlabel="Year", title="Annual fire response time trends")
    ax.set_ylim(0, data["90th_Percentile"].max() * 1.15)
    ax.legend(frameon=False, ncol=3, loc="lower left")
    save_figure(fig, "02_annual_response_trends.png", "Source: year_summary.csv | The 90th percentile describes the slower end of the response distribution.")


def plot_hourly_patterns():
    """Compare mean historical response time by incident hour."""
    data = load_report("hour_summary.csv", index_col=0).sort_index()
    fig, ax = plt.subplots(figsize=(10, 5.3))
    ax.axvspan(3.5, 7.5, color=ORANGE, alpha=0.13, label="Early morning (04–07)")
    ax.axvspan(17.5, 21.5, color=TEAL, alpha=0.13, label="Evening (18–21)")
    ax.plot(data.index, data["Mean"], color=BLUE, marker="o", markersize=4, linewidth=2.2)
    ax.set(xlabel="Hour of day (local time)", ylabel="Mean response time (minutes)", title="Fire responses are slower in the early morning")
    ax.set_xticks(range(0, 24, 2))
    ax.set_xlim(-0.5, 23.5)
    ax.legend(frameon=False, loc="best")
    save_figure(fig, "03_hourly_response_patterns.png", "Source: hour_summary.csv | 2022–2025. Associations do not establish causes or total FDNY workload.")


def plot_model_performance():
    """Compare chronological testing MAE across models and baselines."""
    data = load_report("final_testing_results.csv").sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(10, 5.5))
    colors = [TEAL if name == "Linear Regression" else GRAY if "Baseline" in name else BLUE for name in data["Model"]]
    bars = ax.barh(data["Model"], data["MAE"], color=colors)
    ax.bar_label(bars, fmt="%.2f s", padding=5)
    ax.set(xlabel="Mean absolute error (seconds; lower is better)", title="Linear Regression leads the 2025 testing comparison")
    ax.set_xlim(0, data["MAE"].max() * 1.17)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "04_model_performance.png", "Source: final_testing_results.csv | 37,200 testing incidents; models trained on 2022–2023.")


def plot_feature_importance():
    """Compare grouped permutation importance across all four regressors."""
    data = load_report("grouped_permutation_importance.csv")
    comparison = data.pivot(index="Feature_Group", columns="Model", values="Importance")
    comparison = comparison.reindex(index=["Temporal Information", "Alarm Source", "Geography"], columns=MODEL_NAMES)
    fig, ax = plt.subplots(figsize=(10, 5.8))
    comparison.plot(kind="barh", ax=ax, color=MODEL_COLORS, width=0.77)
    ax.set(xlabel="Increase in MAE after shuffling (seconds)", ylabel="", title="Geography provides the most predictive information")
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "05_feature_importance.png", "Source: grouped_permutation_importance.csv | 10,000 validation records, five repeats; not causal effects.")


def plot_geographic_clusters():
    """Show incident and long-response shares in the historical clusters."""
    data = load_report("kmeans_cluster_summary.csv", index_col="Cluster").sort_index()
    # Shares use all clustered incidents as denominators, not all NYC incidents.
    shares = data[["ZIP_Code_Count", "Total_Incidents", "Long_Response_Count"]]
    shares = shares.div(shares.sum(axis=0), axis=1) * 100
    shares = shares.T
    shares.index = ["ZIP codes", "Fire incidents", "Long responses"]
    shares.columns = [f"Cluster {int(c)}" for c in shares.columns]
    fig, ax = plt.subplots(figsize=(9, 5.2))
    shares.plot(kind="barh", stacked=True, ax=ax, color=[ORANGE, BLUE], width=0.58)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", label_type="center", color="white", fontsize=10)
    ax.set(xlabel="Share of clustered population", ylabel="", title="Long responses are concentrated in Cluster 0")
    ax.set_xlim(0, 100)
    ax.xaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(["Cluster 0 — longer response", "Cluster 1 — shorter response"], frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=2, fontsize=9)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "06_geographic_clusters.png", "Source: kmeans_cluster_summary.csv | 167 ZIP codes, 98,250 clustered incidents, 2022–2024.")


def plot_cluster_validation():
    """Compare long-response rates for fixed historical ZIP memberships."""
    data = load_report("final_cluster_comparison.csv", index_col="Cluster").sort_index()
    comparison = data[["2022_2024_Long_Response_Rate", "2025_Long_Response_Rate"]].copy()
    comparison.columns = ["2022–2024", "2025"]
    comparison.index = [f"Cluster {int(c)}" for c in comparison.index]
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    comparison.plot(kind="bar", ax=ax, color=[GRAY, BLUE], rot=0, width=0.62)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.2f%%", padding=4)
    ax.set(ylabel="Long-response rate", xlabel="", title="Geographic response disparities persisted in 2025")
    ax.set_ylim(0, comparison.max().max() * 1.28)
    ax.yaxis.set_major_formatter(PercentFormatter(100))
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="x", visible=False)
    save_figure(fig, "07_cluster_temporal_validation.png", "Source: final_cluster_comparison.csv | Long response: at least 394 s; 2025 matched coverage: 95.02%.")


def plot_response_stages():
    """Compare timestamp-derived response stages for validated 2025 incidents."""
    data = load_report("cluster_response_stages.csv", index_col="Cluster_Group")
    comparison = data.loc[["Longer Response", "Shorter Response", "Unmatched"], ["Assignment_Seconds", "Activation_Seconds", "Post_Activation_Seconds"]].copy()
    comparison.columns = ["Assignment", "Activation", "Post-activation"]
    comparison.index = ["Cluster 0", "Cluster 1", "Unmatched"]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    comparison.plot(kind="barh", stacked=True, ax=ax, color=[ORANGE, GRAY, BLUE], width=0.58)
    # Label the post-activation segment and the total duration.
    ax.bar_label(ax.containers[-1], fmt="%.1f s", label_type="center", color="white")
    for i, total in enumerate(comparison.sum(axis=1)):
        ax.text(total + 4, i, f"{total:.1f} s", va="center", fontsize=10)
    ax.set(xlabel="Average timestamp-derived duration (seconds)", ylabel="", title="Most of the geographic gap occurs after activation")
    ax.set_xlim(0, comparison.sum(axis=1).max() * 1.19)
    ax.invert_yaxis()
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, -0.25), ncol=3, fontsize=9)
    ax.grid(axis="y", visible=False)
    save_figure(fig, "08_response_stages.png", "Source: cluster_response_stages.csv | 37,146 validated incidents. Post-activation is not verified unit travel time.")


def plot_improvement_scenarios():
    """Display the sensitivity analysis without implying proven intervention effects."""
    data = load_report("improvement_scenarios.csv").sort_values("Reduction_Percentage")
    labels = [f"{value:g}%" for value in data["Reduction_Percentage"]]
    fig, ax = plt.subplots(figsize=(9.5, 5.8))
    bars = ax.bar(labels, data["Simulated_Long_Responses"], color=[GRAY, BLUE, BLUE, BLUE])
    ax.bar_label(bars, labels=[f"{int(n):,}\n({r:.2f}%)" for n, r in zip(data["Simulated_Long_Responses"], data["Simulated_Long_Response_Rate"])], padding=5, fontsize=10)
    ax.set(xlabel="Assumed reduction in post-activation duration", ylabel="Incidents at or above 394 seconds", title="Hypothetical improvements in longer-response areas")
    ax.set_ylim(0, data["Simulated_Long_Responses"].max() * 1.26)
    ax.grid(axis="x", visible=False)
    save_figure(fig, "09_improvement_scenarios.png", "Source: improvement_scenarios.csv | 8,254 validated Cluster 0 incidents. Scenarios are not measured outcomes.")


def plot_research_summary():
    """Create a concise portfolio summary using exported numerical results."""
    cleaning = load_report("data_cleaning_summary.csv")
    final_count = cleaning.loc[cleaning["Cleaning Stage"] == "Final cleaned records", "Record Count"].iloc[0]
    selected = load_report("selected_model_results.csv").iloc[0]
    clusters = load_report("final_cluster_testing_results.csv", index_col="Cluster")
    detection = load_report("final_delay_detection_results.csv").set_index("Model")
    recall = detection.loc[selected["Model"], "Recall"] * 100
    ratio = clusters.loc[0, "Long_Response_Rate"] / clusters.loc[1, "Long_Response_Rate"]
    scenario = load_report("improvement_scenarios.csv")
    moderate = scenario.loc[scenario["Reduction_Percentage"] == 10].iloc[0]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.axis("off")
    ax.text(0.02, 0.94, "NYC FIRE EMERGENCY RESPONSE ANALYSIS", fontsize=20, fontweight="bold", color=DARK, transform=ax.transAxes)
    ax.text(0.02, 0.87, "Historical data science research | 2022–2025", fontsize=12, color=GRAY, transform=ax.transAxes)

    # Arrange six headline findings in three rows of two columns.
    metrics = [
        (f"{int(final_count):,}", "Cleaned fire incidents"),
        (f"{selected['MAE']:.2f} s", "Linear Regression test MAE"),
        (f"{selected['MAE_Improvement_Percentage']:.2f}%", "MAE improvement vs median baseline"),
        (f"{ratio:.2f}x", "2025 Cluster 0 vs Cluster 1 long-response rate"),
        (f"{recall:.2f}%", "Long-response detection recall (394 s)"),
        (f"{int(moderate['Long_Responses_Reduced']):,}", "Fewer long responses in 10% scenario*"),
    ]
    for i, (value, label) in enumerate(metrics):
        x = 0.02 + (i % 2) * 0.50
        y = 0.72 - (i // 2) * 0.23
        ax.text(x, y, value, fontsize=30, fontweight="bold", color=BLUE, transform=ax.transAxes)
        ax.text(x, y - 0.075, label, fontsize=10.5, color=DARK, transform=ax.transAxes)
    save_figure(fig, "10_research_summary.png", "*Hypothetical reduction in post-activation duration; not a verified intervention. Not for operational dispatch.")


def main():
    """Create the output folder and generate all ten figures."""
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plot_boroughs()
    plot_annual_trends()
    plot_hourly_patterns()
    plot_model_performance()
    plot_feature_importance()
    plot_geographic_clusters()
    plot_cluster_validation()
    plot_response_stages()
    plot_improvement_scenarios()
    plot_research_summary()
    print(f"\nAll 10 figures saved to: {OUTPUT}")


if __name__ == "__main__":
    main()
