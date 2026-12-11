import json

import httpx
import pandas as pd
import pytest

from ingestion import (
    DataCleaner,
    DataIngestor,
    DataMergeError,
    EnrichmentError,
    ExploratoryAnalyzer,
    RestApiEnricher,
    merge_datasets,
)
from run_eda import load_and_clean


def test_ingestor_reads_csv_json_and_archive(tmp_path):
    csv_path = tmp_path / "records.csv"
    csv_path.write_text("id,value\n1,first\n", encoding="utf-8")
    json_path = tmp_path / "records.json"
    json_path.write_text(json.dumps([{"id": 2, "value": "second"}]), encoding="utf-8")
    archive_path = tmp_path / "tables.zip"
    import zipfile

    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.writestr("nested/archive.json", '[{"id": 3, "value": "third"}]')

    ingestor = DataIngestor()
    assert ingestor.load_file(csv_path).iloc[0]["id"] == 1
    assert ingestor.load_file(json_path).iloc[0]["value"] == "second"
    assert ingestor.load_archive(archive_path)["archive"].iloc[0]["id"] == 3


def test_cleaner_converts_schema_deduplicates_and_fills_missing():
    cleaner = DataCleaner()
    source = pd.DataFrame(
        {"id": ["a", "a", "b"], "age": ["20", "20", "not-a-number"], "city": ["X", "X", None]}
    )

    result = cleaner.clean(
        source,
        schema={"age": "integer"},
        duplicate_subset=["id"],
        protected_columns={"id"},
    )

    assert len(result) == 2
    assert str(result["age"].dtype) == "Int64"
    assert result["age"].isna().sum() == 0
    assert result.loc[1, "age"] == 20
    assert result.loc[1, "city"] == "X"
    assert cleaner.last_report["duplicates_removed"] == 1
    assert cleaner.last_report["missing_after"]["city"] == 0


@pytest.mark.parametrize(
    ("how", "expected_ids"),
    [
        ("inner", {"2"}),
        ("left", {"1", "2"}),
        ("outer", {"1", "2", "3"}),
    ],
)
def test_merge_supports_join_modes_and_key_dtype_mismatch(how, expected_ids):
    left = pd.DataFrame({"Customer ID": [1, 2], "name": ["A", "B"]})
    right = pd.DataFrame({"Customer ID": ["2", "3"], "amount": [10, 20]})

    result = merge_datasets(left, right, on="Customer ID", how=how)

    assert set(result["Customer ID"]) == expected_ids


def test_merge_rejects_unknown_join_mode():
    with pytest.raises(DataMergeError, match="inner, left, outer"):
        merge_datasets(pd.DataFrame({"id": [1]}), pd.DataFrame({"id": [1]}), on="id", how="right")


def test_rest_enricher_handles_timeout_status_and_success():
    def success(request):
        assert request.url.params["lead_id"] == "lead-1"
        return httpx.Response(200, json={"data": {"industry": "Technology"}})

    client = httpx.Client(transport=httpx.MockTransport(success))
    enricher = RestApiEnricher("https://example.test/enrich", id_param="lead_id", client=client)
    enriched = enricher.enrich(pd.DataFrame({"Account Id": ["lead-1"]}), id_column="Account Id")
    assert enriched.loc[0, "api_industry"] == "Technology"
    client.close()

    def unavailable(_request):
        return httpx.Response(503, json={"error": "down"})

    client = httpx.Client(transport=httpx.MockTransport(unavailable))
    with pytest.raises(EnrichmentError, match="HTTP 503"):
        RestApiEnricher("https://example.test/enrich", client=client).fetch_record("lead-1")
    client.close()

    def timeout(_request):
        raise httpx.ReadTimeout("timed out", request=httpx.Request("GET", "https://example.test"))

    client = httpx.Client(transport=httpx.MockTransport(timeout))
    with pytest.raises(EnrichmentError, match="timed out"):
        RestApiEnricher("https://example.test/enrich", client=client).fetch_record("lead-1")
    client.close()


def test_project_eda_exports_labelled_charts_and_summary(tmp_path):
    from pathlib import Path

    project_root = Path(__file__).resolve().parents[1]
    datasets, cleaning = load_and_clean(project_root)

    report = ExploratoryAnalyzer(datasets).create_report(tmp_path, cleaning_reports=cleaning)

    chart_paths = [tmp_path / item["file"] for item in report["visualizations"]]
    assert len(chart_paths) >= 5
    assert all(path.is_file() and path.stat().st_size > 1000 for path in chart_paths)
    assert {item["join_type"] for item in report["joins"].values()} == {
        "inner",
        "left",
        "outer",
    }
    assert (tmp_path / "exploratory_summary.md").is_file()
    assert (tmp_path / "exploratory_summary.json").is_file()
    assert (tmp_path / "numerical_summary.csv").is_file()
