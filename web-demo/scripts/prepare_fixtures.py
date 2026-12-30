#!/usr/bin/env python3
"""Build redistributable browser fixtures from the recorded Studio exports."""
from __future__ import annotations
import argparse, hashlib, json
from datetime import date
from pathlib import Path
from typing import Any

EXPECTED = {
    "comparison": "investigation-comparison(1).json",
    "insufficient": "investigation-result(2).json",
    "diagnostic": "uncertainty-diagnostic(1).json",
}
FALLBACK = {key: name.removesuffix("(1).json").removesuffix("(2).json") + ".json" for key, name in EXPECTED.items()}
SENSITIVE_KEYS = {"endpoint", "runtime_metadata"}

def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()
                if k not in SENSITIVE_KEYS and not k.endswith("_sha256")}
    if isinstance(value, list): return [clean(item) for item in value]
    return value

def resolve(downloads: Path, key: str, requested: str) -> Path:
    candidates = [downloads / requested, downloads / FALLBACK[key]]
    for path in candidates:
        if path.is_file(): return path
    raise FileNotFoundError(f"Missing {requested} (also checked {FALLBACK[key]}) in {downloads}")

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--downloads", type=Path, default=Path.home() / "Downloads")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parents[1] / "src/data")
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    provenance = {"fixture_schema": "ua010d-browser-fixtures-v1", "prepared_on": date.today().isoformat(),
                  "source_directory": "user Downloads folder (path omitted)", "sources": {}}
    loaded = {}
    for key, requested in EXPECTED.items():
        path = resolve(args.downloads, key, requested)
        original = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(original, dict): raise ValueError(f"{path.name}: top-level JSON must be an object")
        loaded[key] = original
        provenance["sources"][key] = {"filename": path.name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "bytes": path.stat().st_size, "export_schema": original.get("schema_version")}
    comparison = loaded["comparison"]
    assert comparison.get("schema_version") == "uaai-investigation-comparison-v1"
    assert len(comparison.get("results", [])) == 3
    strategies = {row.get("configuration", {}).get("strategy") for row in comparison["results"]}
    assert strategies == {"initial_only", "ordinary_continuation", "entity_conditioned"}
    for strategy in ["initial_only", "ordinary_continuation", "entity_conditioned"]:
        result = next(row["result"] for row in comparison["results"] if row["configuration"]["strategy"] == strategy)
        assert result.get("trace") and result.get("evidence") and result.get("decision")
    insufficient = loaded["insufficient"]
    assert insufficient.get("schema_version") == "uaai-investigation-studio-export-v1"
    assert insufficient["result"].get("question") and len(insufficient["result"].get("evidence", [])) == 8
    diagnostic = loaded["diagnostic"]
    assert len(diagnostic["result"]["adaptive_details"].get("requirements", [])) == 4
    assert len(diagnostic["result"].get("trace", [])) > 0
    outputs = {
      "veyra-comparison.json": {"kind": "recorded_comparison", "question": comparison["question"], "requested_strategies": comparison["requested_strategies"], "results": comparison["results"]},
      "w3-insufficient.json": {"kind": "recorded_investigation", "configuration": insufficient["configuration"], "result": insufficient["result"]},
      "veyra-diagnostic.json": {"kind": "recorded_diagnostic", "configuration": diagnostic["configuration"], "result": diagnostic["result"]},
    }
    for name, value in outputs.items(): (args.output / name).write_text(json.dumps(clean(value), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"sources": provenance["sources"], "fixtures": {n: (args.output/n).stat().st_size for n in outputs}, "provenance": "provenance.json"}, indent=2))

if __name__ == "__main__": main()
