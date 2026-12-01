"""
Author: Shuai Fan (75816524)
Group 9: Yunzhe Xu (22843688), Bo Huang (96107407), Zili Feng (72651233), Shuai Fan (75816524)

Unit tests for data_integrity_analyzer.py using pytest.
"""

import numpy as np
import pandas as pd
import pytest

from data_integrity_analyzer import (
    AccuracyAnalyzer,
    CompletenessAnalyzer,
    ConsistencyAnalyzer,
    DataIntegrityAnalyzer,
    DatasetIngester,
    ValidityAnalyzer,
    _matches_enum,
    _validate_dataframe,
)


def test_validate_dataframe_checks():
    """Tests _validate_dataframe for valid input, non-DataFrame input, and duplicate columns."""
    # Valid DataFrame passes without error
    _validate_dataframe(pd.DataFrame({"a": [1, 2], "b": [3, 4]}))

    # Non-DataFrame raises TypeError
    with pytest.raises(TypeError):
        _validate_dataframe({"a": [1, 2]})  # type: ignore[arg-type]

    # Duplicate column names raise ValueError
    dup_df = pd.DataFrame([[1, 2]], columns=["dup", "dup"])
    with pytest.raises(ValueError):
        _validate_dataframe(dup_df)


def test_matches_enum_prevents_bool_int_coercion():
    """Tests that booleans (True/False) do not falsely match numeric enum values like 1/0."""
    # True should not match enum [1, 2]
    assert _matches_enum(True, [1, 2]) is False
    # False should not match enum [0, 1]
    assert _matches_enum(False, [0, 1]) is False
    # Integer 1 should match enum [1, 2]
    assert _matches_enum(1, [1, 2]) is True
    # String should match string enum
    assert _matches_enum("admin", ["admin", "user"]) is True


def test_dataset_ingester_formats(tmp_path):
    """Tests ingesting CSV files, list of dicts, DataFrame copy, and invalid inputs."""
    # 1. CSV loading
    csv_path = tmp_path / "sample.csv"
    csv_path.write_text("name,age\nAlice,28\nBob,34\n", encoding="utf-8-sig")
    df_csv = DatasetIngester.ingest(str(csv_path))
    assert len(df_csv) == 2
    assert list(df_csv.columns) == ["name", "age"]

    # 2. List of dicts loading
    df_list = DatasetIngester.ingest([{"name": "Alice", "age": 28}, {"name": "Bob", "age": 34}])
    assert len(df_list) == 2
    assert df_list.loc[0, "name"] == "Alice"

    # 3. DataFrame returns a copy so modifying it does not mutate original
    orig_df = pd.DataFrame({"x": [10, 20]})
    copied_df = DatasetIngester.ingest(orig_df)
    copied_df.loc[0, "x"] = 999
    assert orig_df.loc[0, "x"] == 10

    # 4. Invalid inputs raise expected exceptions
    with pytest.raises(ValueError):
        DatasetIngester.load_from_csv("does_not_exist_99999.csv")

    with pytest.raises(TypeError):
        DatasetIngester.load_from_list([{"a": 1}, "bad_row"])  # type: ignore[list-item]

    with pytest.raises(TypeError):
        DatasetIngester.ingest(12345)  # type: ignore[arg-type]


def test_completeness_analyzer():
    """Tests CompletenessAnalyzer on missing values, blank strings, and empty DataFrames."""
    # Empty DataFrame returns 100.0 score
    empty_res = CompletenessAnalyzer.evaluate(pd.DataFrame())
    assert empty_res["score"] == 100.0
    assert empty_res["total_missing"] == 0

    # DataFrame with None, NaN, empty string, and whitespace-only string
    df = pd.DataFrame({
        "col_a": ["ok", "", "   ", "fine"],
        "col_b": [1.0, None, np.nan, 4.0],
    })
    res = CompletenessAnalyzer.evaluate(df)
    assert res["column_details"]["col_a"]["missing_count"] == 2
    assert res["column_details"]["col_b"]["missing_count"] == 2
    assert res["total_missing"] == 4
    assert res["score"] == 50.0


def test_consistency_analyzer():
    """Tests ConsistencyAnalyzer for duplicate rows and mixed types within a column."""
    df = pd.DataFrame({
        "id": [1, 1, 2],
        "mixed": [100, 100, "not_int"],
    })
    res = ConsistencyAnalyzer.evaluate(df)
    assert res["duplicate_rows"] == 2
    assert res["type_conflicts"]["mixed"]["mixed_types"] is True
    assert res["type_conflicts"]["id"]["mixed_types"] is False


def test_accuracy_analyzer():
    """Tests AccuracyAnalyzer with IQR, Z-score, and numeric boundary checks."""
    df = pd.DataFrame({
        "age": [20, 21, 22, 23, 150],  # 150 is an outlier and outside (0, 120)
        "score": [80, 82, 81, 79, 80],
    })
    iqr_res = AccuracyAnalyzer.evaluate(df, bounds={"age": (0, 120)}, method="iqr")
    assert iqr_res["outliers_detected"]["age"] >= 1
    assert iqr_res["boundary_violations"]["age"] == 1

    z_res = AccuracyAnalyzer.evaluate(df, bounds={"age": (0, 120)}, method="zscore")
    assert "outliers_detected" in z_res
    assert z_res["boundary_violations"]["age"] == 1


def test_validity_analyzer():
    """Tests ValidityAnalyzer for type, regex, enum (including True vs 1), date, and missing column."""
    df = pd.DataFrame({
        "email": ["valid@example.com", "bad-email"],
        "role_code": [True, 1],  # True should fail enum [1, 2], 1 should pass
        "created_at": ["2026-05-01", "2026/05/01"],
    })
    schema = {
        "email": {"type": "string", "regex": r"^[\w\.-]+@[\w\.-]+\.\w+$"},
        "role_code": {"type": "int", "enum": [1, 2]},
        "created_at": {"type": "date", "format": "%Y-%m-%d"},
        "extra_col": {"type": "string"},
    }
    res = ValidityAnalyzer.evaluate(df, schema=schema)
    assert "email" in res["validation_errors"]
    assert "role_code" in res["validation_errors"]
    assert "created_at" in res["validation_errors"]
    assert "extra_col" in res["validation_errors"]
    assert res["score"] < 100.0


def test_data_integrity_analyzer_orchestrator():
    """Tests end-to-end DataIntegrityAnalyzer report structure and score calculation."""
    # Empty dataset case
    empty_analyzer = DataIntegrityAnalyzer([])
    empty_report = empty_analyzer.run_analysis()
    assert empty_report["overall_integrity_score"] == 0.0
    assert "warning" in empty_report

    # Clean dataset case
    clean_df = pd.DataFrame({
        "age": [25, 30, 35, 40],
        "role": ["admin", "user", "admin", "user"],
    })
    analyzer = DataIntegrityAnalyzer(clean_df)
    report = analyzer.run_analysis(
        schema={"role": {"type": "string", "enum": ["admin", "user"]}},
        bounds={"age": (18, 65)},
        outlier_method="iqr",
    )
    assert report["row_count"] == 4
    assert report["column_count"] == 2
    assert report["overall_integrity_score"] == 100.0