"""Build the v1 manifest from the three revision-pinned ViHealthQA CSVs."""
import csv
import hashlib
import json
import math
import random
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

REVISION = "d90a62deedfc822a15de3f35535bb41474e4d3f4"
FILES = {"train": "train.csv", "validation": "val.csv", "test": "test.csv"}
EXPECTED_HASHES = {
    "train.csv": "fb60de543365aa387f88c987b5c94d2fffa38e978ccc8b1cb5f629a662d77fea",
    "val.csv": "01f252abcc950da4b2bb719e4b66afbd4e86bf2653768f8dcfe6197d5207009a",
    "test.csv": "316245708fdc158364bc95d5a3d9aed30be178512dd1ea9979c10814f5f9ded6",
}
# Match the historical corpus before applying separate duplicate grouping.
PII = re.compile(r"(?<!\w)(?:\+?84|0)\d{9,10}(?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}")


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold())


def near_duplicates(texts):
    shingles = []
    for text in texts:
        words = normalized(text)
        shingles.append(set(zip(words, words[1:], words[2:])))
    frequency = Counter(term for terms in shingles for term in terms)
    prefixes = defaultdict(list)
    for i, terms in enumerate(shingles):
        if len(terms) < 4:
            continue
        prefix = sorted(terms, key=lambda term: (frequency[term], term))
        prefix = prefix[:len(terms) - math.ceil(0.8 * len(terms)) + 1]
        candidates = {j for term in prefix for j in prefixes[term]}
        for j in sorted(candidates):
            other = shingles[j]
            intersection = len(terms & other)
            if 5 * intersection >= 4 * (len(terms) + len(other) - intersection):
                yield i, j
        for term in prefix:
            prefixes[term].append(i)


def build(root):
    hashes = {}
    rows, historical = [], {}
    gold_by_text, docs = {}, {}
    for split, filename in FILES.items():
        path = root / filename
        hashes[filename] = sha(path.read_bytes())
        if hashes[filename] != EXPECTED_HASHES[filename]:
            raise ValueError(f"{filename} does not match the frozen dataset revision")
        with path.open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        if split == "validation":
            historical = {
                records[i]["id"]: f"d{j:03d}"
                for j, i in enumerate(random.Random(2026).sample(range(len(records)), 100))
            }
        for record in records:
            query_id = f"{split}-{record['id']}"
            answer = PII.sub("[đã ẩn]", record["answer"]).strip()
            if answer and answer not in gold_by_text:
                gold_by_text[answer] = query_id
                docs[query_id] = {"sha256": sha(answer.encode()), "url": record["link"]}
            rows.append({
                "query_id": query_id,
                "original_split": split,
                "gold_id": gold_by_text.get(answer),
                "question": PII.sub("[đã ẩn]", record["question"]).strip(),
                "answer": answer,
            })
    parent = list(range(len(rows)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        a, b = sorted([find(i), find(j)])
        parent[b] = a

    pairs = {}
    for field in ("question", "answer"):
        texts = [row[field] for row in rows]
        first = {}
        for i, value in enumerate(texts):
            key = tuple(normalized(value))
            if key:
                union(i, first.setdefault(key, i))
        count = 0
        for i, j in near_duplicates(texts):
            union(i, j)
            count += rows[i]["original_split"] != rows[j]["original_split"]
        pairs[field] = count

    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[find(i)].append(row)
    order = {"historical_dev": 0, "train": 1, "tune": 2, "test": 3}
    for members in groups.values():
        valid = []
        group_id = min(row["query_id"] for row in members)
        for row in members:
            row["near_duplicate_group"] = group_id
            row["partition"] = "excluded_invalid"
            if row["question"] and row["gold_id"]:
                split = row["original_split"]
                proposed = "tune" if split == "validation" else split
                if split == "validation" and row["query_id"].split("-", 1)[1] in historical:
                    proposed = "historical_dev"
                    row["historical_id"] = historical[row["query_id"].split("-", 1)[1]]
                valid.append((proposed, row))
        if valid:
            winner = min((part for part, _ in valid), key=order.get)
            for part, row in valid:
                row["partition"] = part if part == winner else "excluded_cross_split"
    for row in rows:
        del row["question"], row["answer"]
    counts = Counter(row["partition"] for row in rows)
    assert counts["historical_dev"] == 100 and counts["test"] > 0
    assert len(docs) == 9895 and len(rows) == len({r["query_id"] for r in rows}) == 10015
    assert all(len({r["partition"] for r in group if r["partition"] in order}) <= 1 for group in groups.values())
    return {
        "dataset": "tarudesu/ViHealthQA", "revision": REVISION, "input_sha256": hashes,
        "partition_counts": counts, "cross_split_jaccard_pairs": pairs,
        "cross_split_groups": sum(
            len({r["original_split"] for r in group}) > 1 for group in groups.values()
        ),
        "documents": docs, "queries": rows,
    }


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1])), ensure_ascii=False, sort_keys=True, separators=(",", ":")))
