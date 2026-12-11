from __future__ import annotations

import json
import io
import zipfile
from pathlib import Path
from typing import Any, Mapping

import httpx
import pandas as pd


class DataTypeError(ValueError):
    """Raised when a source file cannot be parsed into tabular records."""


class DataMergeError(ValueError):
    """Raised when datasets cannot be merged with the requested key and join."""


class EnrichmentError(RuntimeError):
    """Raised when an external REST API cannot enrich a record."""


class DataIngestor:
    """Load tabular records from CSV, Excel, and JSON files or ZIP archives."""

    SUPPORTED_SUFFIXES = {".csv", ".xlsx", ".xls", ".json"}

    def load_file(self, path: str | Path) -> pd.DataFrame:
        source = Path(path)
        suffix = source.suffix.lower()
        if suffix not in self.SUPPORTED_SUFFIXES:
            raise DataTypeError(f"Unsupported input format: {suffix or '(no extension)'}")
        try:
            if suffix == ".csv":
                return pd.read_csv(source)
            if suffix in {".xlsx", ".xls"}:
                return pd.read_excel(source, sheet_name=0)
            return self._read_json(source.read_text(encoding="utf-8-sig"))
        except (
            OSError,
            UnicodeError,
            ValueError,
            ImportError,
            zipfile.BadZipFile,
            pd.errors.ParserError,
        ) as exc:
            raise DataTypeError(f"Could not load {source.name}: {exc}") from exc

    def load_archive(self, path: str | Path) -> dict[str, pd.DataFrame]:
        archive_path = Path(path)
        try:
            with zipfile.ZipFile(archive_path) as archive:
                loaded: dict[str, pd.DataFrame] = {}
                for member in archive.infolist():
                    suffix = Path(member.filename).suffix.lower()
                    if member.is_dir() or suffix not in self.SUPPORTED_SUFFIXES:
                        continue
                    try:
                        content = archive.read(member)
                        if suffix == ".csv":
                            frame = pd.read_csv(io.BytesIO(content))
                        elif suffix in {".xlsx", ".xls"}:
                            frame = pd.read_excel(io.BytesIO(content), sheet_name=0)
                        else:
                            frame = self._read_json(content.decode("utf-8-sig"))
                    except (
                        OSError,
                        UnicodeError,
                        ValueError,
                        ImportError,
                        zipfile.BadZipFile,
                        pd.errors.ParserError,
                    ) as exc:
                        raise DataTypeError(
                            f"Could not load {member.filename} from {archive_path.name}: {exc}"
                        ) from exc
                    name = Path(member.filename).stem.lower()
                    if name in loaded:
                        raise DataTypeError(f"Archive contains duplicate dataset name: {name}")
                    loaded[name] = frame
                return loaded
        except (OSError, zipfile.BadZipFile) as exc:
            raise DataTypeError(f"Could not open archive {archive_path.name}: {exc}") from exc

    def load_directory(self, directory: str | Path) -> dict[str, pd.DataFrame]:
        root = Path(directory)
        if not root.is_dir():
            raise DataTypeError(f"Input directory does not exist: {root}")
        datasets: dict[str, pd.DataFrame] = {}
        for path in sorted(root.iterdir()):
            if path.is_file() and path.suffix.lower() in self.SUPPORTED_SUFFIXES:
                name = path.stem.lower()
                if name in datasets:
                    raise DataTypeError(f"Directory contains duplicate dataset name: {name}")
                datasets[name] = self.load_file(path)
        return datasets

    @staticmethod
    def _read_json(text: str) -> pd.DataFrame:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            try:
                return pd.read_json(text, lines=True)
            except ValueError as exc:
                raise DataTypeError(f"JSON is neither a document nor valid JSON Lines: {exc}") from exc
        if isinstance(value, list):
            return pd.json_normalize(value)
        if isinstance(value, dict):
            for key in ("records", "results", "data", "items"):
                if isinstance(value.get(key), list):
                    return pd.json_normalize(value[key])
            return pd.json_normalize(value)
        raise DataTypeError("JSON root must be an object or an array of records.")


class DataCleaner:
    """Normalize declared types, deduplicate rows, and resolve missing values."""

    def __init__(self) -> None:
        self.last_report: dict[str, Any] = {}

    def clean(
        self,
        frame: pd.DataFrame,
        *,
        schema: Mapping[str, str] | None = None,
        duplicate_subset: list[str] | None = None,
        protected_columns: set[str] | None = None,
    ) -> pd.DataFrame:
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("DataCleaner.clean expects a pandas DataFrame.")
        cleaned = frame.copy()
        schema = dict(schema or {})
        protected = set(protected_columns or ())
        missing_schema_columns = set(schema).difference(cleaned.columns)
        if missing_schema_columns:
            raise ValueError(
                f"Schema columns are absent from data: {', '.join(sorted(missing_schema_columns))}"
            )
        if duplicate_subset:
            missing_keys = set(duplicate_subset).difference(cleaned.columns)
            if missing_keys:
                raise ValueError(f"Duplicate key columns are absent: {', '.join(sorted(missing_keys))}")
        for column in cleaned.columns:
            if cleaned[column].dtype == "object" or isinstance(cleaned[column].dtype, pd.StringDtype):
                cleaned[column] = cleaned[column].replace(r"^\s*$", pd.NA, regex=True)
            if column in schema:
                cleaned[column] = self._coerce(cleaned[column], schema[column], column)

        duplicates_before = int(cleaned.duplicated(subset=duplicate_subset).sum())
        cleaned = cleaned.drop_duplicates(subset=duplicate_subset, keep="first").copy()
        missing_before = cleaned.isna().sum().astype(int).to_dict()
        for column in cleaned.columns:
            if column in protected or not cleaned[column].isna().any():
                continue
            if pd.api.types.is_numeric_dtype(cleaned[column]):
                median = cleaned[column].median()
                if pd.notna(median):
                    cleaned[column] = cleaned[column].fillna(median)
            elif pd.api.types.is_datetime64_any_dtype(cleaned[column]):
                continue
            else:
                modes = cleaned[column].mode(dropna=True)
                replacement = modes.iloc[0] if not modes.empty else "Unknown"
                cleaned[column] = cleaned[column].fillna(replacement)
        self.last_report = {
            "input_rows": int(len(frame)),
            "output_rows": int(len(cleaned)),
            "duplicates_removed": duplicates_before,
            "missing_before": missing_before,
            "missing_after": cleaned.isna().sum().astype(int).to_dict(),
            "schema_applied": schema,
        }
        return cleaned.reset_index(drop=True)

    @staticmethod
    def _coerce(series: pd.Series, kind: str, column: str) -> pd.Series:
        kind = kind.lower()
        if kind in {"number", "numeric", "float"}:
            return pd.to_numeric(series, errors="coerce")
        if kind in {"integer", "int"}:
            numeric = pd.to_numeric(series, errors="coerce")
            return numeric.round().astype("Int64")
        if kind in {"string", "str"}:
            return series.astype("string").str.strip()
        if kind in {"datetime", "date"}:
            return pd.to_datetime(series, errors="coerce")
        if kind in {"boolean", "bool"}:
            values = series.astype("string").str.strip().str.lower()
            mapping = {
                "true": True,
                "false": False,
                "yes": True,
                "no": False,
                "1": True,
                "0": False,
            }
            return values.map(mapping).astype("boolean")
        raise ValueError(f"Unsupported schema type {kind!r} for column {column!r}.")


def merge_datasets(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    on: str | list[str],
    how: str,
    suffixes: tuple[str, str] = ("_left", "_right"),
    indicator: bool = False,
) -> pd.DataFrame:
    """Merge tables after normalizing key dtypes; supports inner, left, and outer joins."""
    if how not in {"inner", "left", "outer"}:
        raise DataMergeError("Join type must be one of: inner, left, outer.")
    keys = [on] if isinstance(on, str) else list(on)
    if not keys:
        raise DataMergeError("At least one join key is required.")
    missing_left = set(keys).difference(left.columns)
    missing_right = set(keys).difference(right.columns)
    if missing_left or missing_right:
        missing = sorted(missing_left.union(missing_right))
        raise DataMergeError(f"Join key columns are missing: {', '.join(missing)}")
    left_copy, right_copy = left.copy(), right.copy()
    for key in keys:
        left_values, right_values = left_copy[key], right_copy[key]
        both_numeric = (
            pd.api.types.is_numeric_dtype(left_values)
            and pd.api.types.is_numeric_dtype(right_values)
        )
        if both_numeric:
            left_copy[key] = pd.to_numeric(left_values, errors="coerce")
            right_copy[key] = pd.to_numeric(right_values, errors="coerce")
        else:
            left_copy[key] = left_values.astype("string").str.strip()
            right_copy[key] = right_values.astype("string").str.strip()
    try:
        return left_copy.merge(
            right_copy,
            on=keys,
            how=how,
            suffixes=suffixes,
            indicator=indicator,
            validate=None,
        )
    except (ValueError, pd.errors.MergeError) as exc:
        raise DataMergeError(f"{how.title()} join failed: {exc}") from exc


class RestApiEnricher:
    """Fetch one trusted API record per input row with explicit timeout/status errors."""

    def __init__(
        self,
        endpoint: str,
        *,
        id_param: str = "id",
        timeout: float = 10.0,
        headers: Mapping[str, str] | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        if timeout <= 0:
            raise ValueError("REST API timeout must be greater than zero.")
        self.endpoint = endpoint
        self.id_param = id_param
        self.timeout = timeout
        self.headers = dict(headers or {})
        self._client = client

    def fetch_record(self, identifier: Any) -> dict[str, Any]:
        try:
            if self._client is None:
                response = httpx.get(
                    self.endpoint,
                    params={self.id_param: identifier},
                    headers=self.headers,
                    timeout=self.timeout,
                )
            else:
                response = self._client.get(
                    self.endpoint,
                    params={self.id_param: identifier},
                    headers=self.headers,
                    timeout=self.timeout,
                )
            response.raise_for_status()
            payload = response.json()
        except httpx.TimeoutException as exc:
            raise EnrichmentError(f"Enrichment API timed out after {self.timeout:g}s.") from exc
        except httpx.HTTPStatusError as exc:
            raise EnrichmentError(
                f"Enrichment API returned HTTP {exc.response.status_code}."
            ) from exc
        except httpx.RequestError as exc:
            raise EnrichmentError(f"Enrichment API request failed: {exc}") from exc
        except ValueError as exc:
            raise EnrichmentError("Enrichment API returned invalid JSON.") from exc
        if isinstance(payload, dict):
            for wrapper in ("data", "result", "record"):
                if isinstance(payload.get(wrapper), dict):
                    return payload[wrapper]
            return payload
        if isinstance(payload, list) and len(payload) == 1 and isinstance(payload[0], dict):
            return payload[0]
        raise EnrichmentError("Enrichment API must return one JSON object per identifier.")

    def enrich(
        self,
        frame: pd.DataFrame,
        *,
        id_column: str,
        prefix: str = "api_",
    ) -> pd.DataFrame:
        if id_column not in frame.columns:
            raise ValueError(f"Enrichment ID column is absent: {id_column}")
        if not prefix:
            raise ValueError("Enrichment column prefix must not be empty.")
        rows: list[dict[str, Any]] = []
        for identifier in frame[id_column]:
            if pd.isna(identifier):
                rows.append({})
                continue
            result = self.fetch_record(identifier)
            rows.append({f"{prefix}{key}": value for key, value in result.items()})
        enriched = pd.DataFrame(rows, index=frame.index)
        overlaps = set(frame.columns).intersection(enriched.columns)
        if overlaps:
            raise ValueError(f"Enrichment columns collide with source data: {', '.join(sorted(overlaps))}")
        return pd.concat([frame.copy(), enriched], axis=1)
