"""Export the full (un-sampled) BPIC17 `combined` projection for BranchingModel training.

Usage (from project root):
    python src/process_model/export_combined_log.py
    python src/process_model/export_combined_log.py --input data/BPI2017.xes
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import pm4py

RARE_ACTIVITIES_TO_DROP = {
    "W_Personal Loan collection",
    "W_Shortened completion",
    "W_Assess potential fraud",
    "O_Sent (online only)",
}


def resolve_input_path(explicit_path: Path | None) -> Path:
    if explicit_path is not None:
        if explicit_path.exists():
            return explicit_path
        raise FileNotFoundError(f"Файл не найден: {explicit_path.resolve()}")

    project_root = Path(__file__).resolve().parents[2]
    candidates = [
        project_root / "data" / "BPI2017.xes",
        project_root / "data" / "BPI2017.xes.gz",
        project_root / "data" / "raw" / "BPI_Challenge_2017.xes",
        project_root / "data" / "raw" / "BPI_Challenge_2017.xes.gz",
        project_root / "data" / "raw" / "BPI_Challenge_2017.parquet",
        project_root / "data" / "processed" / "bpic17.parquet",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate

    searched = "\n  - ".join(str(c.resolve()) for c in candidates)
    raise FileNotFoundError(f"Не удалось найти BPIC17. Проверены пути:\n  - {searched}")


def load_event_dataframe(input_path: Path) -> pd.DataFrame:
    suffixes = "".join(input_path.suffixes).lower()
    if suffixes.endswith(".parquet"):
        raw_df = pd.read_parquet(input_path)
    elif suffixes.endswith(".csv") or suffixes.endswith(".csv.gz"):
        raw_df = pd.read_csv(input_path)
    else:
        loaded = pm4py.read_xes(str(input_path))
        raw_df = loaded if isinstance(loaded, pd.DataFrame) else pm4py.convert_to_dataframe(loaded)

    raw_df["time:timestamp"] = pd.to_datetime(raw_df["time:timestamp"], utc=True)
    return pm4py.format_dataframe(
        raw_df,
        case_id="case:concept:name",
        activity_key="concept:name",
        timestamp_key="time:timestamp",
    )


def build_combined_view(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Full combined projection: A/O=complete, W_Handle leads=schedule, other W_=start (22 tasks)."""
    clean_df = raw_df[~raw_df["concept:name"].astype(str).str.strip().isin(RARE_ACTIVITIES_TO_DROP)].copy()
    lc = clean_df["lifecycle:transition"].astype(str).str.lower()
    act = clean_df["concept:name"].astype(str)
    is_leads = act == "W_Handle leads"
    is_other_w = act.str.startswith("W_") & ~is_leads
    mask = (
        (is_leads & (lc == "schedule"))
        | (is_other_w & (lc == "start"))
        | (~act.str.startswith("W_") & (lc == "complete"))
    )
    return clean_df.loc[mask].copy().sort_values(["case:concept:name", "time:timestamp"], kind="mergesort")


def main() -> None:
    project_root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Export full BPIC17 combined projection.")
    parser.add_argument("--input", type=Path, default=None, help="Path to raw BPIC17 (.xes/.xes.gz/.parquet/.csv)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=project_root / "data" / "processed",
        help="Output directory",
    )
    parser.add_argument("--xes", action="store_true", help="Export XES (enabled by default)")
    parser.add_argument("--no-xes", action="store_true", help="Do not export an XES file")
    args = parser.parse_args()

    in_path = resolve_input_path(args.input)
    raw_df = load_event_dataframe(in_path)
    combined_df = build_combined_view(raw_df)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = args.out_dir / "bpic17_combined.parquet"
    csv_gz_path = args.out_dir / "bpic17_combined.csv.gz"

    combined_df.to_parquet(parquet_path, index=False)
    combined_df.to_csv(csv_gz_path, index=False, compression="gzip")

    print(
        f"Готово! Кейсов: {combined_df['case:concept:name'].nunique():,}, "
        f"событий: {len(combined_df):,}, активностей: {combined_df['concept:name'].nunique()}"
    )
    print(f"Сохранено Parquet : {parquet_path.resolve()}")
    print(f"Сохранено CSV.GZ  : {csv_gz_path.resolve()}")

    if not args.no_xes:
        xes_path = args.out_dir / "bpic17_combined.xes"
        pm4py.write_xes(
            combined_df,
            str(xes_path),
            case_id_key="case:concept:name",
        )
        print(f"Сохранено XES      : {xes_path.resolve()}")


if __name__ == "__main__":
    main()
