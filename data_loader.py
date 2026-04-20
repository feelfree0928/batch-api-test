from __future__ import annotations

import csv
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List

from config import AppConfig


TITLE_COLUMNS = (
    "berufsart_code",
    "berufsart_label",
    "reporting_required",
    "beruf_code",
    "title_m_de",
    "title_m_fr",
    "title_m_it",
    "title_w_de",
    "title_w_fr",
    "title_w_it",
)

CATEGORY_COLUMNS = (
    "id",
    "parent",
    "child",
    "legacy_systematic",
    "match_score",
    "notes",
)


def normalize_text(value: str) -> str:
    value = unicodedata.normalize("NFKD", value or "")
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = value.lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return re.sub(r"\s+", " ", value).strip()


def compact_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))


@dataclass(frozen=True)
class StandardizedTitleRecord:
    beruf_code: str
    berufsart_code: str
    berufsart_label: str
    reporting_required: bool
    canonical_title: str
    all_titles: tuple[str, ...]

    @property
    def normalized_titles(self) -> tuple[str, ...]:
        return tuple(normalize_text(title) for title in self.all_titles if title)

    def to_prompt_entry(self) -> tuple[str, str]:
        """Return (code, canonical_DE_title) for compact prompt injection."""
        return (self.beruf_code, self.canonical_title)


@dataclass(frozen=True)
class CategoryRecord:
    category_id: str
    parent: str
    child: str
    legacy_systematic: str
    match_score: str
    notes: str

    def aliases(self) -> tuple[str, ...]:
        values = [self.parent, self.child, self.legacy_systematic, self.notes]
        return tuple(value for value in values if value and value.lower() != "not found")


@dataclass(frozen=True)
class ReferenceData:
    standardized_titles: list[StandardizedTitleRecord]
    title_by_code: dict[str, StandardizedTitleRecord]
    title_lookup: dict[str, list[str]]
    prompt_titles_json: str
    categories: list[CategoryRecord]
    categories_by_parent: dict[str, list[str]]
    category_lookup: dict[str, list[dict[str, str]]]
    prompt_categories_json: str

    def is_valid_title(self, code: str, title: str) -> bool:
        record = self.title_by_code.get(str(code))
        if not record:
            return False
        return title in record.all_titles or title == record.canonical_title

    def is_valid_category_pair(self, parent: str, child: str) -> bool:
        return child in self.categories_by_parent.get(parent, [])


def _read_rows(path: Path, columns: tuple[str, ...]) -> Iterable[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        next(reader, None)
        for raw_row in reader:
            if not raw_row:
                continue
            padded = list(raw_row[: len(columns)]) + [""] * max(0, len(columns) - len(raw_row))
            yield dict(zip(columns, padded))


def load_standardized_titles(path: Path) -> list[StandardizedTitleRecord]:
    records: list[StandardizedTitleRecord] = []
    for row in _read_rows(path, TITLE_COLUMNS):
        titles = tuple(
            title.strip()
            for title in (
                row["title_m_de"],
                row["title_m_fr"],
                row["title_m_it"],
                row["title_w_de"],
                row["title_w_fr"],
                row["title_w_it"],
            )
            if title and title.strip()
        )
        canonical_title = next((title for title in titles if title), row["berufsart_label"].strip())
        record = StandardizedTitleRecord(
            beruf_code=row["beruf_code"].strip(),
            berufsart_code=row["berufsart_code"].strip(),
            berufsart_label=row["berufsart_label"].strip(),
            reporting_required=row["reporting_required"].strip().lower() == "ja",
            canonical_title=canonical_title,
            all_titles=titles,
        )
        records.append(record)
    return records


def build_title_lookup(records: Iterable[StandardizedTitleRecord]) -> dict[str, list[str]]:
    lookup: dict[str, list[str]] = {}
    for record in records:
        values = set(record.normalized_titles)
        values.add(normalize_text(record.berufsart_label))
        for value in values:
            if not value:
                continue
            lookup.setdefault(value, [])
            if record.beruf_code not in lookup[value]:
                lookup[value].append(record.beruf_code)
    return lookup


def load_job_categories(path: Path) -> list[CategoryRecord]:
    records: list[CategoryRecord] = []
    for row in _read_rows(path, CATEGORY_COLUMNS):
        parent = row["parent"].strip()
        child = row["child"].strip()
        if not parent or not child:
            continue
        records.append(
            CategoryRecord(
                category_id=row["id"].strip(),
                parent=parent,
                child=child,
                legacy_systematic=row["legacy_systematic"].strip(),
                match_score=row["match_score"].strip(),
                notes=row["notes"].strip(),
            )
        )
    return records


def build_categories_by_parent(records: Iterable[CategoryRecord]) -> dict[str, list[str]]:
    categories_by_parent: dict[str, list[str]] = {}
    for record in records:
        categories_by_parent.setdefault(record.parent, [])
        if record.child not in categories_by_parent[record.parent]:
            categories_by_parent[record.parent].append(record.child)
    return categories_by_parent


def build_category_lookup(records: Iterable[CategoryRecord]) -> dict[str, list[dict[str, str]]]:
    lookup: dict[str, list[dict[str, str]]] = {}
    for record in records:
        entry = {"parent": record.parent, "child": record.child, "id": record.category_id}
        for alias in record.aliases():
            normalized = normalize_text(alias)
            if not normalized:
                continue
            lookup.setdefault(normalized, [])
            if entry not in lookup[normalized]:
                lookup[normalized].append(entry)
    return lookup


def load_reference_data(config: AppConfig) -> ReferenceData:
    title_records = load_standardized_titles(config.runtime.standardized_titles_csv)
    category_records = load_job_categories(config.runtime.job_categories_csv)

    title_by_code = {record.beruf_code: record for record in title_records}
    title_lookup = build_title_lookup(title_records)
    categories_by_parent = build_categories_by_parent(category_records)
    category_lookup = build_category_lookup(category_records)

    # Compact dict {code: title_DE} — keeps prompt well within the 200k token limit.
    # All multilingual aliases are retained only in title_by_code for validation.
    prompt_titles = {code: record.canonical_title for code, record in title_by_code.items()}
    prompt_categories = categories_by_parent

    return ReferenceData(
        standardized_titles=title_records,
        title_by_code=title_by_code,
        title_lookup=title_lookup,
        prompt_titles_json=compact_json(prompt_titles),
        categories=category_records,
        categories_by_parent=categories_by_parent,
        category_lookup=category_lookup,
        prompt_categories_json=compact_json(prompt_categories),
    )
