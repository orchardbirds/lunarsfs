"""Validate MLCommons Croissant 1.0 JSON-LD metadata for LunarSFS-Bench.

Checks required Croissant 1.0 specification fields (context vocab, Dataset type,
conformsTo, distribution FileObject/FileSet IDs, recordSet Field references,
dataTypes, and cross-referenced source IDs), plus `mlcroissant` if installed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def validate_croissant_file(path: Path) -> list[str]:
    errors: list[str] = []
    doc = json.loads(path.read_text(encoding="utf-8"))

    # 1. Top-level MLCommons Croissant 1.0 required fields
    ctx = doc.get("@context", {})
    for key in ("@vocab", "cr", "dct", "sc", "conformsTo", "recordSet", "field", "source", "dataType"):
        if key not in ctx:
            errors.append(f"Missing @context key: {key}")

    if doc.get("@type") not in ("sc:Dataset", "Dataset", "https://schema.org/Dataset"):
        errors.append(f"Invalid @type: {doc.get('@type')}")
    if doc.get("conformsTo") != "http://mlcommons.org/croissant/1.0":
        errors.append(f"Invalid conformsTo: {doc.get('conformsTo')}")
    for req in ("name", "description", "license", "url", "version", "citeAs", "datePublished", "distribution", "recordSet"):
        if not doc.get(req):
            errors.append(f"Missing required top-level field: {req}")

    # 2. Distribution integrity
    dist_ids: set[str] = set()
    for d in doc.get("distribution", []):
        did = d.get("@id")
        dtype = d.get("@type")
        if not did:
            errors.append(f"Distribution entry missing @id: {d}")
            continue
        if did in dist_ids:
            errors.append(f"Duplicate distribution @id: {did}")
        dist_ids.add(did)
        if dtype == "cr:FileObject" and not d.get("contentUrl"):
            errors.append(f"FileObject {did} missing contentUrl")
        if dtype == "cr:FileSet" and not d.get("includes"):
            errors.append(f"FileSet {did} missing includes glob")
        if not d.get("encodingFormat"):
            errors.append(f"Distribution {did} missing encodingFormat")

    # 3. RecordSet & Field referential integrity
    rs_ids: set[str] = set()
    for rs in doc.get("recordSet", []):
        rid = rs.get("@id")
        if not rid or rs.get("@type") != "cr:RecordSet":
            errors.append(f"Invalid RecordSet: {rid}")
            continue
        rs_ids.add(rid)
        fields = rs.get("field", [])
        if not fields:
            errors.append(f"RecordSet {rid} has zero fields")
        for f in fields:
            fid = f.get("@id")
            if f.get("@type") != "cr:Field" or not fid or not f.get("name"):
                errors.append(f"Invalid Field in {rid}: {f}")
            if not f.get("dataType"):
                errors.append(f"Field {fid} missing dataType")
            src = f.get("source", {})
            ref = (src.get("fileObject") or src.get("fileSet") or {}).get("@id")
            if ref not in dist_ids:
                errors.append(f"Field {fid} references unknown distribution @id: {ref}")

    # Optional official mlcroissant validation if installed
    try:
        import mlcroissant as mlc  # type: ignore

        ds = mlc.Dataset(jsonld=str(path))
        _ = ds.metadata
        print("[mlcroissant] Official mlcroissant validation PASSED!")
    except ImportError:
        print("[croissant-check] mlcroissant not installed; strict Croissant 1.0 schema check used.")
    except Exception as exc:
        errors.append(f"mlcroissant error: {exc}")

    return errors


def main() -> None:
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("paper/benchmark/croissant.json")
    errs = validate_croissant_file(target)
    if errs:
        print("CROISSANT VALIDATION FAILED:")
        for e in errs:
            print("  -", e)
        sys.exit(1)
    doc = json.loads(target.read_text(encoding="utf-8"))
    n_dist = len(doc["distribution"])
    n_rs = len(doc["recordSet"])
    n_f = sum(len(r["field"]) for r in doc["recordSet"])
    print(f"CROISSANT 1.0 VALIDATION PASSED -> {target} ({n_dist} distributions, {n_rs} recordSets, {n_f} fields)")


if __name__ == "__main__":
    main()
