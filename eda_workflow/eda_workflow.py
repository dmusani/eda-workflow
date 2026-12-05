import logging
import os
import warnings
from typing import Optional, TypedDict

import pandas as pd
from pydantic import BaseModel, Field

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

logger = logging.getLogger(__name__)
WORKFLOW_NAME = "eda_workflow"
LOG_PATH = os.path.join(os.getcwd(), "logs/")
PROMPTS_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(filename: str) -> str:
    """Load a prompt template from the prompts directory."""
    prompt_path = os.path.join(PROMPTS_DIR, filename)
    with open(prompt_path, "r") as f:
        return f.read()


# ---------------------------------------------------------------------------
# Analysis helpers
#
# Pure pandas functions: DataFrame in, JSON-friendly dict out. They are kept at
# module level so they can be tested without an LLM or a compiled graph. Output
# sizes are capped because each result is stringified into an LLM prompt.
# ---------------------------------------------------------------------------
MAX_GROUP_CARDINALITY = 20   # a column with more unique values is not a useful grouping key
MAX_GROUP_COLUMNS = 3
MAX_NUMERIC_COLUMNS = 5
MAX_GROUPS_SHOWN = 10
CORRELATION_THRESHOLD = 0.3  # minimum |r| reported as a relationship
ETA_SQUARED_THRESHOLD = 0.06  # medium effect size or larger
MAX_FINDINGS = 10
DATE_PATTERN = r"^\s*\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}"


def _split_columns(df: pd.DataFrame):
    numeric = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = df.select_dtypes(include=["object", "category"]).columns.tolist()
    return numeric, categorical


def _grouping_columns(df: pd.DataFrame, categorical: list) -> list:
    """Categorical columns with few enough unique values to group by (excludes ID-like columns)."""
    return [
        col for col in categorical
        if 2 <= df[col].nunique() <= MAX_GROUP_CARDINALITY
        and df[col].nunique() <= len(df) * 0.5
    ]


def _compute_aggregates(df: pd.DataFrame) -> dict:
    """Group-by count, mean and sum of the numeric columns for each low-cardinality categorical column."""
    numeric, categorical = _split_columns(df)
    group_cols = _grouping_columns(df, categorical)[:MAX_GROUP_COLUMNS]
    value_cols = numeric[:MAX_NUMERIC_COLUMNS]

    if not group_cols or not value_cols:
        return {
            "group_columns": group_cols,
            "value_columns": value_cols,
            "aggregates": {},
            "note": "Needs at least one low-cardinality categorical column and one numeric column.",
        }

    aggregates = {}
    for group_col in group_cols:
        grouped = df.groupby(group_col)
        stats = grouped[value_cols].agg(["mean", "sum"]).round(2)
        counts = grouped.size().sort_values(ascending=False)
        aggregates[group_col] = {
            str(group): {
                "count": int(counts[group]),
                **{
                    f"{col}_{stat}": float(stats.loc[group, (col, stat)])
                    for col in value_cols
                    for stat in ("mean", "sum")
                },
            }
            for group in counts.head(MAX_GROUPS_SHOWN).index
        }

    return {
        "group_columns": group_cols,
        "value_columns": value_cols,
        "aggregates": aggregates,
    }


def _analyze_relationships(df: pd.DataFrame) -> dict:
    """Pearson correlations between numeric columns, and eta-squared for categorical -> numeric."""
    numeric, categorical = _split_columns(df)
    usable = [col for col in numeric if df[col].nunique() > 1]

    numeric_pairs = []
    if len(usable) >= 2:
        corr = df[usable].corr()
        for i, col_a in enumerate(usable):
            for col_b in usable[i + 1:]:
                value = corr.loc[col_a, col_b]
                if pd.notna(value) and abs(value) >= CORRELATION_THRESHOLD:
                    numeric_pairs.append(
                        {"column_a": col_a, "column_b": col_b, "correlation": round(float(value), 3)}
                    )
        numeric_pairs.sort(key=lambda p: abs(p["correlation"]), reverse=True)

    # Eta-squared: share of a numeric column's variance explained by a categorical column (0 to 1).
    categorical_effects = []
    for group_col in _grouping_columns(df, categorical)[:MAX_GROUP_COLUMNS]:
        for num_col in usable[:MAX_NUMERIC_COLUMNS]:
            sub = df[[group_col, num_col]].dropna()
            total_ss = ((sub[num_col] - sub[num_col].mean()) ** 2).sum()
            if total_ss == 0:
                continue
            grouped = sub.groupby(group_col)[num_col]
            between_ss = (grouped.count() * (grouped.mean() - sub[num_col].mean()) ** 2).sum()
            eta_squared = float(between_ss / total_ss)
            if eta_squared >= ETA_SQUARED_THRESHOLD:
                categorical_effects.append(
                    {"categorical_column": group_col, "numeric_column": num_col,
                     "eta_squared": round(eta_squared, 3)}
                )
    categorical_effects.sort(key=lambda p: p["eta_squared"], reverse=True)

    return {
        "numeric_columns_compared": usable,
        "strong_numeric_correlations": numeric_pairs[:MAX_FINDINGS],
        "categorical_numeric_associations": categorical_effects[:MAX_FINDINGS],
    }


def _detect_outliers(df: pd.DataFrame) -> dict:
    """IQR outlier detection (1.5x fence = outlier, 3x fence = extreme) for each numeric column."""
    numeric, _ = _split_columns(df)
    checked, skipped, flagged = [], [], []

    for col in numeric:
        series = df[col].dropna()
        if len(series) < 4:
            skipped.append(col)
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            skipped.append(col)  # no spread in the middle 50%, so IQR fences are meaningless
            continue
        checked.append(col)

        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        if outliers.empty:
            continue
        extreme_count = int(((series < q1 - 3 * iqr) | (series > q3 + 3 * iqr)).sum())
        farthest = outliers.reindex((outliers - series.median()).abs().sort_values(ascending=False).index)
        flagged.append({
            "column": col,
            "outlier_count": int(len(outliers)),
            "outlier_pct": round(len(outliers) / len(series) * 100, 2),
            "extreme_outlier_count": extreme_count,
            "lower_fence": round(float(lower), 2),
            "upper_fence": round(float(upper), 2),
            "column_min": round(float(series.min()), 2),
            "column_max": round(float(series.max()), 2),
            "most_extreme_values": [round(float(v), 2) for v in farthest.head(5)],
        })

    flagged.sort(key=lambda f: f["outlier_pct"], reverse=True)
    return {
        "columns_checked": checked,
        "columns_skipped": skipped,
        "columns_with_outliers": [f["column"] for f in flagged],
        "outlier_details": flagged[:MAX_FINDINGS],
    }


def _find_datetime_columns(df: pd.DataFrame) -> dict:
    """Find date columns, including dates stored as strings. Returns {column: parsed datetime Series}."""
    found = {}
    for col in df.select_dtypes(include=["datetime"]).columns:
        found[col] = df[col]
    for col in df.select_dtypes(include=["object"]).columns:
        values = df[col].dropna().astype(str)
        if values.empty or values.str.match(DATE_PATTERN).mean() < 0.9:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().sum() >= 0.9 * df[col].notna().sum():
            found[col] = parsed
    return found


def _analyze_temporal_patterns(df: pd.DataFrame) -> dict:
    """Date range, gaps, volume spikes, and monthly / weekday patterns for each detected date column."""
    numeric, _ = _split_columns(df)
    date_cols = _find_datetime_columns(df)
    if not date_cols:
        return {"datetime_columns": [], "note": "No date columns detected."}

    analysis = {}
    for col, parsed in list(date_cols.items())[:2]:
        dates = parsed.dropna()
        if dates.empty:
            continue
        daily = dates.dt.normalize().value_counts().sort_index()
        full_range = pd.date_range(daily.index.min(), daily.index.max(), freq="D")
        daily = daily.reindex(full_range, fill_value=0)

        # Spikes use Tukey's far fence on daily volume, which is not skewed by the spike itself.
        q1, q3 = daily.quantile(0.25), daily.quantile(0.75)
        spikes = daily[daily > q3 + 3 * (q3 - q1)] if q3 > q1 else daily.iloc[0:0]

        weekdays = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        by_weekday = dates.dt.day_name().value_counts().reindex(weekdays, fill_value=0)
        by_month = dates.dt.to_period("M").value_counts().sort_index()

        monthly_means = {}
        if numeric:
            monthly = (
                df.loc[parsed.notna(), numeric[:3]]
                .groupby(parsed[parsed.notna()].dt.to_period("M"))
                .mean()
                .round(2)
            )
            monthly_means = {str(period): row.to_dict() for period, row in monthly.iterrows()}

        analysis[col] = {
            "start": str(daily.index.min().date()),
            "end": str(daily.index.max().date()),
            "span_days": int(len(daily)),
            "days_with_records": int((daily > 0).sum()),
            "days_without_records": int((daily == 0).sum()),
            "unparseable_values": int(df[col].notna().sum() - len(dates)),
            "daily_records": {
                "mean": round(float(daily.mean()), 2),
                "median": float(daily.median()),
                "max": int(daily.max()),
            },
            "spike_days": {str(day.date()): int(count) for day, count in spikes.sort_values(ascending=False).head(5).items()},
            "records_by_month": {str(period): int(count) for period, count in by_month.items()},
            "records_by_weekday": {day: int(count) for day, count in by_weekday.items()},
            "monthly_means": monthly_means,
        }

    return {"datetime_columns": list(analysis), "analysis": analysis}


class EDAWorkflow:
    """
    Exploratory Data Analysis workflow that performs consistent, first-pass analysis of datasets.
    
    Uses a fixed set of predefined analysis tools to produce structured, tabular outputs.
    Operates sequentially and deterministically through baseline EDA steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Attributes
    ----------
    response : dict or None
        Stores the full response after invoke_workflow() is called.
    """
    
    def __init__(
        self,
        model=None,
        log=False,
        log_path=None,
        checkpointer: Optional[object] = None
    ):
        self.model = model
        self.log = log
        self.log_path = log_path
        self.checkpointer = checkpointer
        self.response = None
        self._compiled_graph = make_eda_baseline_workflow(
            model=model,
            log=log,
            log_path=log_path,
            checkpointer=checkpointer
        )
    
    def invoke_workflow(self, filepath: str, **kwargs):
        """
        Run EDA analysis on the provided dataset.
        
        Parameters
        ----------
        filepath : str
            Path to the dataset file.
        **kwargs
            Additional arguments passed to the underlying graph invoke method.
        
        Returns
        -------
        None
            Results are stored in self.response and accessed via getter methods.
        """
        df = pd.read_csv(filepath)
        
        response = self._compiled_graph.invoke({
            "dataframe": df.to_dict(),
            "results": {},
            "observations": {},
            "current_step": "",
            "summary": "",
            "recommendations": [],
        }, **kwargs)
        
        self.response = response
        return None
    
    def get_summary(self):
        """Retrieves the analysis summary."""
        if self.response:
            return self.response.get("summary")
    
    def get_recommendations(self):
        """Retrieves the recommendations."""
        if self.response:
            return self.response.get("recommendations")
    
    def get_results(self):
        """Retrieves the full analysis results."""
        if self.response:
            return self.response.get("results")
    
    def get_observations(self):
        """Retrieves all observations from analysis steps."""
        if self.response:
            return self.response.get("observations")


def make_eda_baseline_workflow(
    model=None,
    log=False,
    log_path=None,
    checkpointer: Optional[object] = None
):
    """
    Factory function that creates a compiled LangGraph workflow for baseline EDA.
    
    Performs automated first-pass analysis with fixed analysis steps.
    
    Parameters
    ----------
    model : LLM, optional
        Language model for synthesizing findings.
    log : bool, default=False
        Whether to save analysis results to a file.
    log_path : str, optional
        Directory for log files.
    checkpointer : Checkpointer, optional
        LangGraph checkpointer for saving workflow state.
    
    Returns
    -------
    CompiledStateGraph
        Compiled LangGraph workflow ready to process EDA requests.
    """
    if log:
        if log_path is None:
            log_path = LOG_PATH
        if not os.path.exists(log_path):
            os.makedirs(log_path)
    
    class EDAState(TypedDict):
        dataframe: dict
        results: dict
        observations: dict[str, list[str]]
        current_step: str
        summary: str
        recommendations: list[str]
    
    def profile_dataset_node(state: EDAState):
        """Generate dataset profile with basic statistics."""
        logger.info("Profiling dataset")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()
        
        profile = {
            "shape": {"rows": len(df), "columns": len(df.columns)},
            "columns": df.columns.tolist(),
            "dtypes": df.dtypes.astype(str).to_dict(),
            "numeric_columns": numeric_cols,
            "categorical_columns": categorical_cols,
            "numeric_summary": (
                df[numeric_cols].describe().to_dict() if numeric_cols else {}
            ),
            "categorical_summary": {
                col: df[col].value_counts().head(10).to_dict()
                for col in categorical_cols
            },
        }
        
        results["profile_dataset"] = profile
        
        return {
            "current_step": "profile_dataset",
            "results": results,
        }
    
    def analyze_missingness_node(state: EDAState):
        """Analyze missing values in the dataset."""
        logger.info("Analyzing missingness")
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        
        missing_count = df.isnull().sum().to_dict()
        missing_pct = (
            (df.isnull().sum() / len(df) * 100).round(2).to_dict()
        )
        
        high_missing = {col: pct for col, pct in missing_pct.items() if pct > 20}
        
        missingness = {
            "total_rows": len(df),
            "missing_count": missing_count,
            "missing_percentage": missing_pct,
            "high_missing_columns": high_missing,
            "complete_rows": int(df.dropna().shape[0]),
            "complete_rows_pct": (
                round(df.dropna().shape[0] / len(df) * 100, 2)
                if len(df) > 0 else 0
            ),
        }
        
        results["analyze_missingness"] = missingness
        
        return {
            "current_step": "analyze_missingness",
            "results": results,
        }
    
    def _run_analysis(state: EDAState, step_name: str, analysis_fn):
        """Shared node body: rebuild the DataFrame, run one analysis, record it as the current step."""
        logger.info("Running %s", step_name)
        df = pd.DataFrame.from_dict(state.get("dataframe"))
        results = state.get("results", {})
        results[step_name] = analysis_fn(df)
        return {
            "current_step": step_name,
            "results": results,
        }

    def compute_aggregates_node(state: EDAState):
        """Group-by aggregates (count, mean, sum) of numeric columns by categorical columns."""
        return _run_analysis(state, "compute_aggregates", _compute_aggregates)

    def analyze_relationships_node(state: EDAState):
        """Numeric correlations and categorical-to-numeric associations."""
        return _run_analysis(state, "analyze_relationships", _analyze_relationships)

    def detect_outliers_node(state: EDAState):
        """IQR-based outlier detection on numeric columns."""
        return _run_analysis(state, "detect_outliers", _detect_outliers)

    def analyze_temporal_patterns_node(state: EDAState):
        """Date range, gaps, volume spikes and seasonality for detected date columns."""
        return _run_analysis(state, "analyze_temporal_patterns", _analyze_temporal_patterns)

    def extract_observations_node(state: EDAState):
        """Extract observations from the latest analysis results using LLM."""
        logger.info("Extracting observations")
        
        current_step = state.get("current_step", "")
        results = state.get("results", {})
        observations = state.get("observations", {})
        
        if model is None or not current_step or current_step not in results:
            return {"observations": observations}
        
        step_results = results.get(current_step, {})
        
        class ObservationOutput(BaseModel):
            observations: list[str] = Field(description="1-2 concise, actionable observations")
        
        observation_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("extract_observations_system.txt")),
            ("human", load_prompt("extract_observations_human.txt")),
        ])
        
        chain = observation_prompt | model.with_structured_output(ObservationOutput)
        response = chain.invoke({
            "step_name": current_step.replace("_", " ").title(),
            "results": str(step_results)
        })
        
        observations[current_step] = response.observations
        
        return {
            "observations": observations,
        }
    
    def synthesize_findings_node(state: EDAState):
        """Synthesize accumulated findings into summary and recommendations."""
        logger.info("Synthesizing findings")
        
        observations = state.get("observations", {})
        
        if model is None:
            return {
                "summary": "No LLM provided for synthesis",
                "recommendations": [],
            }
        
        class SynthesisOutput(BaseModel):
            summary: str = Field(description="A concise 2-3 sentence summary of key findings")
            recommendations: list[str] = Field(description="3-5 actionable recommendations")
        
        all_observations = []
        for step_name, step_obs in observations.items():
            all_observations.append(f"\n{step_name.replace('_', ' ').title()}:")
            for obs in step_obs:
                all_observations.append(f"  - {obs}")
        
        observations_text = "\n".join(all_observations)
        
        synthesis_prompt = ChatPromptTemplate.from_messages([
            ("system", load_prompt("synthesize_findings_system.txt")),
            ("human", load_prompt("synthesize_findings_human.txt")),
        ])
        
        chain = synthesis_prompt | model.with_structured_output(SynthesisOutput)
        response = chain.invoke({"observations": observations_text})
        
        return {
            "summary": response.summary,
            "recommendations": response.recommendations,
        }
    
    workflow = StateGraph(EDAState)

    # Each analysis step is followed by an LLM observation step, then the next analysis step.
    analysis_steps = [
        ("profile_dataset", profile_dataset_node),
        ("analyze_missingness", analyze_missingness_node),
        ("compute_aggregates", compute_aggregates_node),
        ("analyze_relationships", analyze_relationships_node),
        ("detect_outliers", detect_outliers_node),
        ("analyze_temporal_patterns", analyze_temporal_patterns_node),
    ]

    workflow.set_entry_point(analysis_steps[0][0])
    for i, (step_name, step_fn) in enumerate(analysis_steps):
        observe_name = f"extract_observations_{i + 1}"
        workflow.add_node(step_name, step_fn)
        workflow.add_node(observe_name, extract_observations_node)
        workflow.add_edge(step_name, observe_name)
        next_name = analysis_steps[i + 1][0] if i + 1 < len(analysis_steps) else "synthesize_findings"
        workflow.add_edge(observe_name, next_name)

    workflow.add_node("synthesize_findings", synthesize_findings_node)
    workflow.add_edge("synthesize_findings", END)

    app = workflow.compile(checkpointer=checkpointer, name=WORKFLOW_NAME)
    
    return app
