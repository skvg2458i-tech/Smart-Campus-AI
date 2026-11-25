"""Configurable object taxonomy (ai/taxonomy.yaml) and the waste-classification layer.

Every recognised object gets:
  * object name      (taxonomy entry name, e.g. "plastic bottle")
  * category         PLASTIC_WASTE | PAPER_WASTE | FOOD_WASTE | METAL_WASTE | GLASS_WASTE |
                     OTHER_WASTE | NON_WASTE | DUSTBIN | PERSON | UNKNOWN
  * waste status     WASTE_TYPE (could become litter) | NON_WASTE | UNCERTAIN (unknown object)
                     - refined at runtime by context: a carried waste-type object is "IN USE",
                       not litter (see ai/action_analysis.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

TAXONOMY_PATH = Path(__file__).with_name("taxonomy.yaml")

WASTE_CATEGORIES = ["PLASTIC_WASTE", "PAPER_WASTE", "FOOD_WASTE", "METAL_WASTE", "GLASS_WASTE", "OTHER_WASTE"]
ALL_CATEGORIES = ["PERSON", *WASTE_CATEGORIES, "NON_WASTE", "DUSTBIN", "UNKNOWN"]

# category -> internal kind used by tracking/analysis and the ID prefix shown on screen
KIND = {"PERSON": "person", "NON_WASTE": "item", "DUSTBIN": "bin", "UNKNOWN": "unknown",
        **{c: "waste" for c in WASTE_CATEGORIES}}
DISPLAY = {"PERSON": "PERSON", "PLASTIC_WASTE": "PLASTIC WASTE", "PAPER_WASTE": "PAPER WASTE",
           "FOOD_WASTE": "FOOD WASTE", "METAL_WASTE": "METAL WASTE", "GLASS_WASTE": "GLASS WASTE",
           "OTHER_WASTE": "OTHER WASTE", "NON_WASTE": "NON-WASTE", "DUSTBIN": "DUSTBIN",
           "UNKNOWN": "UNKNOWN OBJECT"}


def waste_status(category: str) -> str:
    if category in WASTE_CATEGORIES:
        return "WASTE_TYPE"
    if category == "UNKNOWN":
        return "UNCERTAIN"
    if category == "PERSON":
        return "-"
    if category == "DUSTBIN":
        return "DUSTBIN"
    return "NON_WASTE"


@dataclass
class Entry:
    name: str
    prompts: list[str]
    category: str
    coco: str | None = None
    conf: float | None = None
    enabled: bool = True

    @property
    def kind(self) -> str:
        return KIND[self.category]


@dataclass
class Taxonomy:
    entries: list[Entry]
    unknown_prompts: list[str] = field(default_factory=list)

    def enabled(self) -> list[Entry]:
        return [e for e in self.entries if e.enabled]

    def by_name(self, name: str) -> Entry | None:
        key = _norm(name)
        return next((e for e in self.entries if _norm(e.name) == key), None)

    # ---- YOLO-World vocabulary: list of prompts + map prompt index -> entry (None = unknown prompt)
    def world_vocab(self) -> tuple[list[str], list[Entry | None]]:
        prompts, owners = [], []
        for e in self.enabled():
            for p in e.prompts:
                prompts.append(p)
                owners.append(e)
        for p in self.unknown_prompts:
            prompts.append(p)
            owners.append(None)
        return prompts, owners

    # ---- standard COCO model: class id -> entry, for entries that name a COCO class
    def coco_map(self, model_names: dict[int, str]) -> dict[int, Entry]:
        by_coco = {_norm(e.coco): e for e in self.enabled() if e.coco}
        return {k: by_coco[_norm(v)] for k, v in model_names.items() if _norm(v) in by_coco}

    # ---- custom model: class name -> entry (falls back to an OTHER_WASTE entry of that name)
    def custom_map(self, model_names: dict[int, str]) -> dict[int, Entry]:
        out = {}
        for k, v in model_names.items():
            e = self.by_name(v) or next((x for x in self.enabled() if _norm(v) in map(_norm, x.prompts)), None)
            out[k] = e or Entry(v.replace("_", " "), [v], "OTHER_WASTE")
        return out


def _norm(s: str | None) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def load_taxonomy(path: Path | str | None = None) -> Taxonomy:
    data = yaml.safe_load(Path(path or TAXONOMY_PATH).read_text(encoding="utf-8"))
    entries = []
    for raw in data["entries"]:
        e = Entry(name=raw["name"], prompts=list(raw.get("prompts") or [raw["name"]]), category=raw["category"],
                  coco=raw.get("coco"), conf=raw.get("conf"), enabled=raw.get("enabled", True))
        if e.category not in ALL_CATEGORIES or e.category == "UNKNOWN":
            raise ValueError(f"taxonomy entry {e.name!r}: invalid category {e.category}")
        entries.append(e)
    names = [_norm(e.name) for e in entries]
    if len(names) != len(set(names)):
        raise ValueError("taxonomy: duplicate entry names")
    return Taxonomy(entries, list(data.get("unknown_prompts") or []))
