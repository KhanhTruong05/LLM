from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


RESULTS_DIR = Path("results")
DEFAULT_RESULTS_FILE = "vietnamese_dynamic_ppe_results.csv"


def list_result_csvs(results_dir: str | Path = RESULTS_DIR) -> list[Path]:
    path = Path(results_dir)
    if not path.exists():
        return []
    return sorted(path.glob("*.csv"))


def load_results_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, encoding="utf-8-sig")
    required = {"task", "variation", "correct"}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(missing)}")

    df = df.copy()
    df["correct"] = df["correct"].map(_to_bool)
    df["task"] = df["task"].fillna("unknown").astype(str)
    df["variation"] = df["variation"].fillna("unknown").astype(str)
    if "base_id" not in df.columns:
        df["base_id"] = df.get("id", pd.Series(["unknown"] * len(df))).fillna("unknown").astype(str)
    return df


def compute_dashboard_metrics(df: pd.DataFrame) -> dict[str, Any]:
    overall_accuracy = float(df["correct"].mean()) if len(df) else 0.0
    by_task = _accuracy_table(df, ["task"])
    by_variation = _accuracy_table(df, ["variation"])
    consistency_by_task = _consistency_by_task(df)
    return {
        "overall_accuracy": overall_accuracy,
        "total": int(len(df)),
        "by_task": by_task,
        "by_variation": by_variation,
        "consistency_by_task": consistency_by_task,
    }


def filter_results(df: pd.DataFrame, tasks: list[str], variations: list[str]) -> pd.DataFrame:
    filtered = df
    if tasks:
        filtered = filtered[filtered["task"].isin(tasks)]
    if variations:
        filtered = filtered[filtered["variation"].isin(variations)]
    return filtered


def main() -> None:
    import streamlit as st

    st.set_page_config(page_title="Vietnamese Dynamic PPE", layout="wide")
    st.title("Vietnamese Dynamic PPE Dashboard")

    csv_files = list_result_csvs(RESULTS_DIR)
    if not csv_files:
        st.info("No CSV files found in results/. Run evaluate.py first.")
        return

    default_index = _default_csv_index(csv_files)
    selected_file = st.sidebar.selectbox(
        "Results CSV",
        csv_files,
        index=default_index,
        format_func=lambda path: path.name,
    )

    try:
        df = load_results_csv(selected_file)
    except ValueError as exc:
        st.error(str(exc))
        return

    tasks = sorted(df["task"].dropna().unique().tolist())
    variations = sorted(df["variation"].dropna().unique().tolist())
    selected_tasks = st.sidebar.multiselect("Task", tasks, default=tasks)
    selected_variations = st.sidebar.multiselect("Variation", variations, default=variations)

    filtered = filter_results(df, selected_tasks, selected_variations)
    metrics = compute_dashboard_metrics(filtered)

    col1, col2 = st.columns(2)
    col1.metric("Overall Accuracy", f"{metrics['overall_accuracy']:.2%}")
    col2.metric("Samples", f"{metrics['total']:,}")

    left, right = st.columns(2)
    with left:
        st.subheader("Accuracy by Task")
        st.bar_chart(metrics["by_task"].set_index("task")["accuracy"] if not metrics["by_task"].empty else pd.Series(dtype=float))

    with right:
        st.subheader("Accuracy by Variation")
        st.bar_chart(
            metrics["by_variation"].set_index("variation")["accuracy"]
            if not metrics["by_variation"].empty
            else pd.Series(dtype=float)
        )

    st.subheader("Consistency by Task")
    consistency = metrics["consistency_by_task"]
    st.bar_chart(
        consistency.set_index("task")["consistency_score"] if not consistency.empty else pd.Series(dtype=float)
    )

    st.subheader("Detailed Results")
    st.dataframe(filtered, use_container_width=True, hide_index=True)


def _accuracy_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=[*columns, "accuracy", "correct", "total"])

    grouped = (
        df.groupby(columns, dropna=False)["correct"]
        .agg(accuracy="mean", correct="sum", total="count")
        .reset_index()
        .sort_values(columns)
    )
    grouped["accuracy"] = grouped["accuracy"].astype(float)
    grouped["correct"] = grouped["correct"].astype(int)
    grouped["total"] = grouped["total"].astype(int)
    return grouped


def _consistency_by_task(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame(columns=["task", "consistency_score", "consistent_groups", "total_groups"])

    grouped = df.groupby(["task", "base_id"], dropna=False)["correct"].agg(lambda values: len(set(values)) <= 1)
    output = (
        grouped.groupby("task")
        .agg(consistency_score="mean", consistent_groups="sum", total_groups="count")
        .reset_index()
        .sort_values("task")
    )
    output["consistency_score"] = output["consistency_score"].astype(float)
    output["consistent_groups"] = output["consistent_groups"].astype(int)
    output["total_groups"] = output["total_groups"].astype(int)
    return output


def _to_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def _default_csv_index(csv_files: list[Path]) -> int:
    for index, path in enumerate(csv_files):
        if path.name == DEFAULT_RESULTS_FILE:
            return index
    return 0


if __name__ == "__main__":
    main()
