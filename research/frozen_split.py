"""Verify the frozen dataset and optionally score BM25 on historical dev."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter_ns

from research.freeze_vihealthqa import EXPECTED_HASHES, FILES, REVISION, sha
from vicare_safe.data import build_kb

MANIFEST = Path(__file__).with_name("vihealthqa-split-v1.json")
MANIFEST_SHA256 = "fd13e10a1f2a0778164991a52e1cd12145f41c46c96a689441031d8c4c33bb5d"


def validate_kb(kb, manifest):
    docs = {
        doc["doc_id"]: {"sha256": sha(doc["text"].encode()), "url": doc["url"]}
        for doc in kb.corpus
    }
    if docs != manifest["documents"]:
        raise ValueError("Corpus documents differ from the frozen manifest")
    rows = {
        f"{split}-{row['id']}": row
        for split, records in kb.rows.items()
        for row in records
    }
    entries = manifest["queries"]
    if len(entries) != len(rows) or {entry["query_id"] for entry in entries} != rows.keys():
        raise ValueError("Query IDs differ from the frozen manifest")

    historical = []
    for entry in entries:
        query_id = entry["query_id"]
        gold_id = entry["gold_id"]
        if kb.gold.get(query_id) != gold_id:
            raise ValueError(f"Gold mismatch for {query_id}")
        if entry["partition"] == "historical_dev":
            historical.append({
                "id": entry["historical_id"],
                "query_id": query_id,
                "question": rows[query_id]["question"],
                "gold_doc_ids": [gold_id],
            })
    return sorted(historical, key=lambda item: item["id"])


def load_frozen(data_dir):
    data = MANIFEST.read_bytes()
    if sha(data) != MANIFEST_SHA256:
        raise ValueError("Frozen manifest checksum mismatch")
    manifest = json.loads(data)
    splits = {}
    for split, filename in FILES.items():
        path = data_dir / filename
        if sha(path.read_bytes()) != EXPECTED_HASHES[filename]:
            raise ValueError(f"{filename} does not match dataset revision {REVISION}")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            splits[split] = list(csv.DictReader(stream))
    kb = build_kb(splits)
    return kb, validate_kb(kb, manifest)


def evaluate_bm25(kb, historical):
    import platform

    import numpy as np
    import scipy

    from vicare_safe.metrics import first_gold_rank, retrieval_summary
    from vicare_safe.retrieval import HybridRetriever

    retriever = HybridRetriever(kb.chunks, np.empty((len(kb.chunks), 0)), embedder=None)
    details, ranks, durations = [], [], []
    for item in historical:
        started = perf_counter_ns()
        hits = retriever.bm25_only(item["question"], k=10)
        durations.append((perf_counter_ns() - started) / 1_000_000)
        ranks.append(first_gold_rank([hit["doc_id"] for hit in hits], set(item["gold_doc_ids"])))
        details.append({
            "id": item["id"], "query_id": item["query_id"], "gold_rank": ranks[-1],
            "hits": [
                {key: hit[key] for key in ("doc_id", "chunk_id", "score")}
                for hit in hits
            ],
        })
    return {
        "method": "BM25 Okapi with accent-folded syllable unigrams and bigrams",
        "partition": "historical_dev",
        "queries": len(historical),
        "metrics": retrieval_summary(ranks, ks=(1, 5, 10)),
        "latency_ms": dict(zip(("p50", "p95"), np.percentile(durations, [50, 95]).tolist())),
        "timing": "In-memory index, excludes build, scores each query once",
        "environment": {"python": platform.python_version(), "machine": platform.machine(),
                        "numpy": np.__version__, "scipy": scipy.__version__},
        "details": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--bm25", action="store_true")
    args = parser.parse_args()
    kb, historical = load_frozen(args.data_dir)
    report = {
        "dataset_revision": REVISION,
        "manifest_sha256": MANIFEST_SHA256,
        "documents": len(kb.corpus),
        "chunks": len(kb.chunks),
        "validated_queries": sum(map(len, kb.rows.values())),
        "historical_dev_queries": len(historical),
    }
    if args.bm25:
        report["baseline"] = evaluate_bm25(kb, historical)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
