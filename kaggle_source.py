"""Small, session-scoped Kaggle dataset loader for DeliverAI."""
from __future__ import annotations

from io import BytesIO
from zipfile import ZipFile, BadZipFile
from typing import Any

import pandas as pd
import requests

DATASET_REF = "mandarathalye/apache-issues-comments-changelog-jira"
API_ROOT = "https://www.kaggle.com/api/v1"


def list_dataset_files(api_token: str = "", dataset_ref: str = DATASET_REF) -> list[dict[str, Any]]:
    """Return Kaggle file metadata. Credentials are never persisted by this module."""
    headers = {"User-Agent": "DeliverAI/1.0"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    response = requests.get(
        f"{API_ROOT}/datasets/list/{dataset_ref}",
        timeout=(15, 45),
        headers=headers,
    )
    response.raise_for_status()
    payload = response.json()
    if isinstance(payload, dict):
        payload = payload.get("files", [])
    if not isinstance(payload, list):
        raise ValueError("Kaggle returned an unexpected dataset file listing.")
    return payload


def _file_name(item: dict[str, Any]) -> str:
    return str(item.get("name") or item.get("fileName") or item.get("ref") or "")


def download_csv(api_token: str, file_name: str, dataset_ref: str = DATASET_REF) -> pd.DataFrame:
    """Download one Kaggle dataset file (Kaggle returns a ZIP) and parse its CSV."""
    headers = {"User-Agent": "DeliverAI/1.0"}
    if api_token:
        headers["Authorization"] = f"Bearer {api_token}"
    response = requests.get(
        f"{API_ROOT}/datasets/download/{dataset_ref}/{file_name}",
        timeout=(30, 300),
        headers=headers,
    )
    response.raise_for_status()
    try:
        with ZipFile(BytesIO(response.content)) as archive:
            candidates = [n for n in archive.namelist() if n.lower().endswith(".csv") and not n.startswith("__MACOSX/")]
            if not candidates:
                raise ValueError(f"No CSV file was found inside Kaggle download for {file_name}.")
            preferred = next((n for n in candidates if n.rsplit("/", 1)[-1].lower() == file_name.rsplit("/", 1)[-1].lower()), candidates[0])
            with archive.open(preferred) as stream:
                return pd.read_csv(stream, low_memory=False)
    except BadZipFile as exc:
        raise ValueError("Kaggle did not return a valid ZIP download. Check the dataset permissions and API token.") from exc


def choose_file(files: list[dict[str, Any]], candidates: tuple[str, ...]) -> str | None:
    """Choose an exact case-insensitive filename, preferring earlier candidates."""
    by_name = {_file_name(item).rsplit("/", 1)[-1].lower(): _file_name(item) for item in files}
    for candidate in candidates:
        if candidate.lower() in by_name:
            return by_name[candidate.lower()]
    return None


def file_size_bytes(files: list[dict[str, Any]], selected_name: str) -> int:
    for item in files:
        if _file_name(item) == selected_name:
            try:
                return int(item.get("totalBytes") or item.get("total_bytes") or 0)
            except (TypeError, ValueError):
                return 0
    return 0
