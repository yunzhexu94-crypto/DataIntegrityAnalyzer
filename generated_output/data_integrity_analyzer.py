"""
Group 9 Member Names and IDs:
- Yunzhe Xu (22843688)
- Bo Huang (96107407)
- Zili Feng (72651233)
- Shuai Fan (75816524)

Data Integrity Analyzer
A clean, modular, single-file Python implementation for dataset integrity assessment.
"""

from typing import List, Dict, Any, Optional, Union
import pandas as pd
import numpy as np
import re
from datetime import datetime


def _validate_dataframe(df: pd.DataFrame) -> None:
    """要求唯一列名和标量的单元格"""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("期望是一个DataFrame")
    if not df.columns.is_unique:
        raise ValueError("列名不是唯一")


def _matches_enum(val: Any, enum_values: List[Any]) -> bool:
    """Checks enum membership while preventing bool vs int/float coercion (True != 1, False != 0)."""
    for allowed in enum_values:
        # Avoid matching bool against non-bool numbers like 1 or 0
        if isinstance(val, bool) != isinstance(allowed, bool):
            continue
        if val == allowed:
            return True
    return False


class DatasetIngester:
    """读取utf-8 csv
    Handles loading and normalization of tabular data sources from CSV files,
    in-memory lists of dictionaries, or pandas DataFrames.
    """

    @staticmethod
    def load_from_csv(file_path: str) -> pd.DataFrame:
        """Loads a tabular dataset from a CSV file path."""
        try:
            return pd.read_csv(file_path, encoding="utf-8-sig")
        except Exception as e:
            raise ValueError(f"Failed to load CSV file: {e}")

    @staticmethod
    def load_from_list(data: List[Dict[str, Any]]) -> pd.DataFrame:
        """Loads a tabular dataset from an in-memory list of dictionaries.
        非字典行明确拒绝"""
        if not isinstance(data, list) or any(not isinstance(row, dict) for row in data):
            raise TypeError("期望值是一个字典")
        df = pd.DataFrame(data)
        _validate_dataframe(df)
        return df

    @classmethod
    def ingest(cls, source: Union[str, List[Dict[str, Any]], pd.DataFrame]) -> pd.DataFrame:
        """Ingests data from various supported formats and returns a normalized pandas DataFrame."""
        if isinstance(source, pd.DataFrame):
            return source.copy()
        elif isinstance(source, str):
            return cls.load_from_csv(source)
        elif isinstance(source, list):
            return cls.load_from_list(source)
        else:
            raise TypeError(
                "Unsupported data source type. Provide a file path (str), list of dicts, or pandas DataFrame."
            )


class CompletenessAnalyzer:
    """Evaluates missing, null, and empty string data points per column and dataset-wide."""

    @staticmethod
    def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
        """Performs completeness check on the dataset."""
        if df.empty:
            return {"score": 100.0, "total_missing": 0, "column_details": {}}

        # Treat empty strings as missing/null as well
        df_processed = df.replace(r"^\s*$", np.nan, regex=True)
        missing_counts = df_processed.isnull().sum().to_dict()
        total_cells = df.size
        total_missing = int(df_processed.isnull().sum().sum())

        column_details = {}
        for col in df.columns:
            missing = missing_counts[col]
            total = len(df)
            completeness_pct = ((total - missing) / total) * 100 if total > 0 else 100.0
            column_details[col] = {
                "missing_count": int(missing),
                "completeness_percentage": round(completeness_pct, 2),
            }

        overall_completeness = (
            round(((total_cells - total_missing) / total_cells) * 100, 2) if total_cells > 0 else 100.0
        )

        return {
            "score": overall_completeness,
            "total_missing": total_missing,
            "column_details": column_details,
        }


class ConsistencyAnalyzer:
    """Evaluates exact duplicate rows and conflicting/mixed data types within columns."""

    @staticmethod
    def evaluate(df: pd.DataFrame) -> Dict[str, Any]:
        """Performs consistency check on the dataset."""
        _validate_dataframe(df)
        if df.empty:
            return {"score": 100.0, "duplicate_rows": 0, "type_conflicts": {}}

        # Count total duplicate rows (including first occurrences as duplicates or pandas default keep=False/first behavior)
        # Standard pandas duplicated() marks subsequent duplicates as True. If we want total duplicate rows participating in duplication:
        # duplicated(keep=False) marks all duplicate rows as True.
        duplicate_rows = int(df.duplicated(keep=False).sum())
        row_score = max(0.0, 100.0 - (duplicate_rows / len(df) * 100)) if len(df) > 0 else 100.0

        type_conflicts = {}
        for col in df.columns:
            non_null_series = df[col].dropna()
            if non_null_series.empty:
                type_conflicts[col] = {"mixed_types": False, "detected_types": []}
                continue

            # Infer basic python types
            types = set(type(v).__name__ for v in non_null_series)
            has_mixed = len(types) > 1
            type_conflicts[col] = {
                "mixed_types": has_mixed,
                "detected_types": list(types),
            }

        conflict_count = sum(1 for v in type_conflicts.values() if v["mixed_types"])
        type_score = (
            max(0.0, 100.0 - (conflict_count / len(df.columns) * 100)) if len(df.columns) > 0 else 100.0
        )

        overall_consistency = round((row_score + type_score) / 2, 2)

        return {
            "score": overall_consistency,
            "duplicate_rows": duplicate_rows,
            "type_conflicts": type_conflicts,
        }


class AccuracyAnalyzer:
    """Evaluates statistical outliers using IQR or Z-score and checks user-defined numeric boundaries."""

    @staticmethod
    def evaluate(
        df: pd.DataFrame, bounds: Optional[Dict[str, tuple]] = None, method: str = "iqr"
    ) -> Dict[str, Any]:
        """Performs accuracy check on numeric columns.
        {"age":(0,120)}
        """
        if df.empty:
            return {"score": 100.0, "outliers_detected": {}, "boundary_violations": {}}

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        outliers_detected = {}
        total_outliers = 0

        for col in numeric_cols:
            series = df[col].dropna()
            if len(series) < 2:
                outliers_detected[col] = 0
                continue

            if method == "iqr":
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                lower_bound = q1 - 1.5 * iqr
                upper_bound = q3 + 1.5 * iqr
                outliers = series[(series < lower_bound) | (series > upper_bound)]
            elif method == "zscore":
                mean = series.mean()
                std = series.std(ddof=1)
                if std == 0 or pd.isna(std):
                    outliers = pd.Series([], dtype=float)
                else:
                    z_scores = (series - mean) / std
                    outliers = series[abs(z_scores) > 3]
            else:
                outliers = pd.Series([], dtype=float)

            outliers_detected[col] = len(outliers)
            total_outliers += len(outliers)

        # Boundary checks
        boundary_violations = {}
        total_violations = 0
        if bounds:
            for col, (min_val, max_val) in bounds.items():
                if col in df.columns:
                    series = df[col].dropna()
                    violations = series[(series < min_val) | (series > max_val)]
                    boundary_violations[col] = len(violations)
                    total_violations += len(violations)

        total_numeric_cells = (
            sum(df[col].dropna().count() for col in numeric_cols) if len(numeric_cols) > 0 else 1
        )
        issues = total_outliers + total_violations
        accuracy_score = (
            max(0.0, 100.0 - (issues / total_numeric_cells * 100)) if total_numeric_cells > 0 else 100.0
        )

        return {
            "score": round(accuracy_score, 2),
            "outliers_detected": outliers_detected,
            "boundary_violations": boundary_violations,
        }


class ValidityAnalyzer:
    """Validates schemas including explicit data types, regex patterns, and enums."""

    @staticmethod
    def evaluate(df: pd.DataFrame, schema: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Any]:
        """Performs validity check based on user-provided schema rules."""
        _validate_dataframe(df)
        if schema is not None and not isinstance(schema, dict):
            raise TypeError("schema 需要是一个字典或者非空")
        if df.empty or not schema:
            return {"score": 100.0, "validation_errors": {}}

        validation_errors = {}
        total_checks = 0
        total_errors = 0

        for col, rules in schema.items():
            col_errors = []
            if col not in df.columns:
                validation_errors[col] = ["Column missing from dataset"]
                total_errors += len(df)
                total_checks += len(df)
                continue

            series = df[col]
            expected_type = rules.get("type")
            regex_pattern = rules.get("regex")
            enum_values = rules.get("enum")
            date_format = rules.get("format", "%Y-%m-%d")

            for idx, val in series.items():
                if pd.isna(val) or val == "":
                    continue  # Completeness analyzer handles missing values

                total_checks += 1
                row_errs = []

                # Type check
                if expected_type == "int" and not isinstance(val, (int, np.integer)):
                    try:
                        int(val)
                    except (ValueError, TypeError):
                        row_errs.append(f"Expected int, got {type(val).__name__}")
                elif expected_type == "float" and not isinstance(val, (float, int, np.floating, np.integer)):
                    try:
                        float(val)
                    except (ValueError, TypeError):
                        row_errs.append(f"Expected float, got {type(val).__name__}")
                elif expected_type == "string" and not isinstance(val, str):
                    row_errs.append(f"Expected string, got {type(val).__name__}")
                elif expected_type == "date":
                    if isinstance(val, str):
                        try:
                            datetime.strptime(val, date_format)
                        except ValueError:
                            row_errs.append(f"Invalid date format, expected {date_format}")
                    elif not isinstance(val, (datetime, pd.Timestamp)):
                        row_errs.append("Invalid date type")

                # Regex check
                if regex_pattern and isinstance(val, str):
                    if not re.match(regex_pattern, val):
                        row_errs.append(f"Value '{val}' does not match regex pattern")

                # Enum check
                if enum_values and not _matches_enum(val, enum_values):
                    row_errs.append(f"Value '{val}' not in allowed enum list")

                if row_errs:
                    total_errors += len(row_errs)
                    col_errors.append({"row": idx, "errors": row_errs})

            if col_errors:
                validation_errors[col] = col_errors

        validity_score = max(0.0, 100.0 - (total_errors / total_checks * 100)) if total_checks > 0 else 100.0

        return {
            "score": round(validity_score, 2),
            "validation_errors": validation_errors,
        }


class DataIntegrityAnalyzer:
    """Main orchestrator executing the 4-pillar analysis and generating comprehensive integrity reports and scores."""

    def __init__(self, data: Union[str, List[Dict[str, Any]], pd.DataFrame]):
        self.df = DatasetIngester.ingest(data)

    def run_analysis(
        self,
        schema: Optional[Dict[str, Dict[str, Any]]] = None,
        bounds: Optional[Dict[str, tuple]] = None,
        outlier_method: str = "iqr",
    ) -> Dict[str, Any]:
        """Runs the four analysis pillars (Completeness, Consistency, Accuracy, Validity)
        and computes the overall weighted integrity score.
        """
        if self.df.empty:
            return {
                "overall_integrity_score": 0.0,
                "row_count": 0,
                "column_count": 0,
                "dimensions": {
                    "completeness": {"score": 0.0},
                    "consistency": {"score": 0.0},
                    "accuracy": {"score": 0.0},
                    "validity": {"score": 0.0},
                },
                "warning": "Dataset is empty. No integrity checks performed.",
            }

        completeness_res = CompletenessAnalyzer.evaluate(self.df)
        consistency_res = ConsistencyAnalyzer.evaluate(self.df)
        accuracy_res = AccuracyAnalyzer.evaluate(self.df, bounds=bounds, method=outlier_method)
        validity_res = ValidityAnalyzer.evaluate(self.df, schema=schema)

        # Aggregate overall score (weighted average of the 4 pillars)
        overall_score = round(
            (
                completeness_res["score"] * 0.25
                + consistency_res["score"] * 0.25
                + accuracy_res["score"] * 0.25
                + validity_res["score"] * 0.25
            ),
            2,
        )

        report = {
            "overall_integrity_score": overall_score,
            "row_count": len(self.df),
            "column_count": len(self.df.columns),
            "dimensions": {
                "completeness": completeness_res,
                "consistency": consistency_res,
                "accuracy": accuracy_res,
                "validity": validity_res,
            },
        }

        return report