"""Structure checks for the project bundle in ``bundle/``.

The bundle follows the OKF 0.3 structure of Brian's Scattered Brain (see the
``project-bundle`` skill in ``.agents/skills/``). These tests keep what CI can
check without that repository's tooling:

- every concept has valid frontmatter (type, status, stage, stance,
  ``generated``, ``x-capability-status``, sources), a ``## Related`` section
  with relation words and links, and footnotes whose definitions match its
  sources;
- every concept is listed in its section index and in the root index, with
  the description and status it carries;
- inline links, local source paths and quoted code paths resolve (anchors are
  not checked; reference-style links are not allowed);
- every current design record is linked from the bundle.

The full OKF checks are run with Brian's Scattered Brain's ``bsb_check.py``
(see the ``project`` skill). The bundle is not part of the sdist: outside a
git checkout, these tests skip.
"""

from __future__ import annotations

import datetime
import re
from pathlib import Path

import pytest
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUNDLE = PROJECT_ROOT / "bundle"
DESIGN = PROJECT_ROOT / "docs" / "development" / "design"

CAPABILITY_STATUSES = {
    "on-main": "on main",
    "in-progress": "in progress",
    "designed": "designed",
    "proposed": "proposed",
}
# The vocabularies of Brian's Scattered Brain (its CONTRIBUTING.md).
CONCEPT_TYPES = {
    "Principle",
    "Technique",
    "Procedure",
    "Checklist",
    "Decision Guide",
    "Pitfall",
    "Component",
    "Software",
    "Data Format",
    "Worked Example",
    "Guideline",
    "Design",
    "Project",
    "Reference",
}
STAGES = {
    "principles",
    "planning",
    "preparation",
    "hardware",
    "designs",
    "measurement",
    "correction",
    "analysis",
    "interpretation",
    "programming",
    "outreach",
    "writing",
    "presenting",
    "teaching",
    "projects",
    "people",
}
STANCES = {"consensus", "practice", "opinion"}
RELATION_WORDS = (
    "Requires",
    "Leads to",
    "Part of",
    "Has part",
    "Corrects for",
    "Measured by",
    "Contrasts with",
    "Example of",
    "See also",
)
REQUIRED_FIELDS = (
    "type",
    "title",
    "description",
    "status",
    "generated",
    "x-bsb-stage",
    "x-bsb-stance",
    "x-capability-status",
    "sources",
)
# Inline links, with an optional title: [text](target) or [text](target "title").
_LINK = re.compile(r"\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_REFERENCE_DEFINITION = re.compile(r"^ {0,3}\[(?!\^)[^\]]+\]:\s", re.MULTILINE)
_FOOTNOTE_USE = re.compile(r"\[\^([^\]\s]+)\](?!:)")
_FOOTNOTE_DEF = re.compile(r"^\[\^([^\]\s]+)\]:(.*)$", re.MULTILINE)
_RELATED_ENTRY = re.compile(r"^\* \*\*(?P<word>[^*]+):\*\* \[[^\]]+\]\((?P<target>[^)\s]+)\)$")

pytestmark = pytest.mark.skipif(
    not (PROJECT_ROOT / ".git").exists(), reason="The bundle is in the git checkout, not in the sdist."
)


def _split(path: Path) -> tuple[dict, str]:
    text = path.read_text(encoding="utf-8")
    if not text.startswith("---\n"):
        return {}, text
    head, body = text[4:].split("\n---\n", 1)
    return yaml.safe_load(head) or {}, body


def _concepts() -> list[Path]:
    if not BUNDLE.is_dir():
        return []
    return sorted(p for p in BUNDLE.rglob("*.md") if p.name not in ("index.md", "log.md"))


def _is_external(target: str) -> bool:
    return bool(re.match(r"[a-z][a-z0-9+.-]*:", target))


def _resolve(path: Path, target: str) -> Path:
    return (path.parent / target.split("#", 1)[0]).resolve()


def _local_targets(path: Path, text: str) -> list[Path]:
    """Resolved local targets of the inline links in ``text``; external URLs and pure anchors are left out."""
    return [_resolve(path, t) for t in _LINK.findall(text) if not _is_external(t) and not t.startswith("#")]


def _local_sources(path: Path, meta: dict) -> list[Path]:
    return [_resolve(path, s["resource"]) for s in meta.get("sources") or [] if not _is_external(s["resource"])]


def _index_entries(index: Path) -> dict[Path, str]:
    """Index lines by the concept they link to."""
    entries = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\* \[[^\]]+\]\(([^)\s]+)\)(.*)$", line)
        if match and not _is_external(match.group(1)):
            entries[_resolve(index, match.group(1))] = match.group(2)
    return entries


def test_bundle_exists_with_root_index_and_log():
    assert BUNDLE.is_dir(), "bundle/ is missing from this checkout"
    meta, _ = _split(BUNDLE / "index.md")
    assert meta.get("okf_version") == "0.3"
    assert meta.get("title") and meta.get("description")
    assert (BUNDLE / "log.md").is_file()
    assert _concepts()


@pytest.mark.parametrize("path", _concepts(), ids=lambda p: str(p.relative_to(BUNDLE)))
def test_concept_is_complete(path: Path):
    meta, body = _split(path)
    missing = [field for field in REQUIRED_FIELDS if not meta.get(field)]
    assert not missing, f"missing frontmatter fields: {missing}"
    assert meta["type"] in CONCEPT_TYPES, meta["type"]
    assert meta["status"] in ("draft", "stable", "deprecated"), meta["status"]
    stages = meta["x-bsb-stage"] if isinstance(meta["x-bsb-stage"], list) else [meta["x-bsb-stage"]]
    assert set(stages) <= STAGES, stages
    assert meta["x-bsb-stance"] in STANCES, meta["x-bsb-stance"]
    assert meta["x-capability-status"] in CAPABILITY_STATUSES, meta["x-capability-status"]
    assert isinstance(meta["description"], str) and meta["description"].strip()

    generated = meta["generated"]
    assert isinstance(generated, dict) and generated.get("by"), "generated needs `by`"
    at = generated.get("at")
    stamp = at if isinstance(at, datetime.datetime) else datetime.datetime.fromisoformat(str(at))
    assert stamp.tzinfo is not None, "generated.at needs a UTC offset (RFC 3339)"

    assert not _REFERENCE_DEFINITION.search(body), "use inline links, not reference-style links"

    assert "## Related" in body
    related = body.split("## Related", 1)[1].split("<!--", 1)[0]
    entries = [line for line in related.splitlines() if line.strip()]
    assert entries
    for line in entries:
        match = _RELATED_ENTRY.match(line)
        assert match, f"malformed Related entry: {line}"
        assert match.group("word") in RELATION_WORDS, line

    sources = {s["id"]: s for s in meta["sources"]}
    used = set(_FOOTNOTE_USE.findall(body))
    assert used, "cite at least one source with a footnote"
    assert used <= set(sources), f"footnotes without a source: {sorted(used - set(sources))}"
    definitions = dict(_FOOTNOTE_DEF.findall(body))
    for label in used:
        assert label in definitions, f"no definition for [^{label}]: run BSB's tools/bsb_footnotes.py"
        expected = f" [{sources[label]['title']}]({sources[label]['resource']})"
        assert definitions[label].startswith(expected), f"[^{label}] does not match its source: rerun bsb_footnotes.py"


def test_every_concept_is_indexed_with_its_description_and_status():
    root = BUNDLE / "index.md"
    root_entries = _index_entries(root)
    for path in _concepts():
        meta, _ = _split(path)
        section_index = path.parent / "index.md"
        assert section_index.is_file(), f"{path.parent} has no index.md"
        section_entries = _index_entries(section_index)
        name = path.relative_to(BUNDLE)
        assert path.resolve() in section_entries, f"{name} is not in its section index"
        assert section_entries[path.resolve()] == f" - {meta['description']}", f"{name}: section index entry differs"
        assert path.resolve() in root_entries, f"{name} is not in the root index"
        status = CAPABILITY_STATUSES[meta["x-capability-status"]]
        assert root_entries[path.resolve()] == f" ({status}) - {meta['description']}", f"{name}: root entry differs"


def test_bundle_links_and_code_paths_resolve():
    broken, absent = [], []
    for path in sorted(BUNDLE.rglob("*.md")):
        meta, body = _split(path)
        assert not _REFERENCE_DEFINITION.search(body), f"{path.name}: use inline links, not reference-style links"
        targets = _local_targets(path, body) + _local_sources(path, meta)
        broken += [f"{path.relative_to(BUNDLE)} -> {t}" for t in targets if not t.exists()]
        for quoted in re.findall(r"`((?:src|tests|scripts|docs|\.agents)/[^`\s]+)`", path.read_text(encoding="utf-8")):
            if not (PROJECT_ROOT / quoted).exists():
                absent.append(f"{path.relative_to(BUNDLE)}: {quoted}")
    assert not broken, f"broken links: {broken}"
    assert not absent, f"quoted paths that do not exist: {absent}"


def test_bundle_links_every_current_design_record():
    linked = set()
    for path in BUNDLE.rglob("*.md"):
        meta, body = _split(path)
        linked |= set(_local_targets(path, body)) | set(_local_sources(path, meta))
    records = sorted(p.resolve() for p in DESIGN.glob("*.md") if p.stem != "index")
    missing = [p.name for p in records if p not in linked]
    assert not missing, f"Link these design records from the bundle: {missing}"
