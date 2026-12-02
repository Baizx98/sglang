"""Freeze multiple distinct official QASPER questions per shared document."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile

from transformers import AutoTokenizer

from horizonkv_activation_cache import digest, save
from horizonkv_shared_prefix import common

ARCHIVE_SHA = "72a52a41193e2838b8074f80ac074b94f956b84886c36a61c58a7df4171bdd72"
SEED = 20261202
URL = "https://qasper-dataset.s3.us-west-2.amazonaws.com/qasper-test-and-evaluator-v0.3.tgz"


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


def text(document):
    sections = []
    for section in document["full_text"]:
        contents = "\n".join(section["paragraphs"])
        sections.append(f"{section['section_name']}\n{contents}")
    return "\n\n".join([document["title"], document["abstract"], *sections])


def answers(item):
    return [a["answer"] for a in item["answers"]]


def make_cases(papers, tok, n):
    options = defaultdict(list)
    for paper_id, doc in papers.items():
        unique = {x["question"].strip(): x for x in doc["qas"] if x["question"].strip()}
        if len(unique) < 4:
            continue
        body = text(doc)
        k = sha(body)
        questions = sorted(unique.values(), key=lambda q: sha(f"{SEED}:{q['question_id']}"))[:4]
        rows = []
        for question in questions:
            q = question["question"].strip()
            prompt = ("Read the complete research paper and answer the question using only its "
                      "contents. If the answer cannot be determined, say so.\n\n"
                      f"Paper:\n{body}\n\nQuestion:\n{q}")
            tokens = tok.apply_chat_template([dict(role="user", content=prompt)],
                                             tokenize=False, add_generation_prompt=True)
            ids = tok.encode(tokens, add_special_tokens=False)
            rid = f"predictive__qasper__{question['question_id']}"
            rows.append(dict(rid=rid, case_id=question["question_id"], dataset="QASPER",
                             task="shared_document_qa", group=paper_id, split="test",
                             document_sha256=k, input_ids=ids, prompt_tokens=len(ids),
                             expected_answer=answers(question),
                             input_ids_sha256=sha(json.dumps(ids, separators=(",", ":")))))
        length = max(r["prompt_tokens"] for r in rows)
        if 3072 <= length <= 8192:
            bucket = 4096 if length <= 4096 else 8192
            prefix = min(common(rows[0]["input_ids"], r["input_ids"]) for r in rows[1:])
            if prefix >= 3000 and min(r["prompt_tokens"] for r in rows) > 3072:
                options[bucket].append((paper_id, rows, prefix))
    chosen, summary = [], []
    for bucket in (4096, 8192):
        sorted_papers = sorted(options[bucket], key=lambda entry: sha(f"{SEED}:{entry[0]}"))
        assert len(sorted_papers) >= n, (bucket, len(sorted_papers), n)
        for paper_id, rows, prefix in sorted_papers[:n]:
            assert len({r["input_ids_sha256"] for r in rows}) == 4
            chosen.extend(r | dict(length_bucket_upper=bucket) for r in rows)
            summary.append(dict(paper_id=paper_id, prefix_tokens=prefix, bucket=bucket,
                                case_ids=[r["case_id"] for r in rows]))
    return chosen, summary, {k: len(v) for k, v in options.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--papers-per-bucket", type=int, default=3)
    cfg = parser.parse_args()
    assert digest(cfg.archive) == ARCHIVE_SHA
    with tarfile.open(cfg.archive) as archive:
        with archive.extractfile("qasper-test-v0.3.json") as stream:
            papers = json.load(stream)
    tok = AutoTokenizer.from_pretrained("/Tan/model/Keye-VL-2.0-30B-A3B", trust_remote_code=True)
    rows, summary, counts = make_cases(papers, tok, cfg.papers_per_bucket)
    cfg.out.mkdir(exist_ok=True, parents=True)
    path = cfg.out / "requests.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    save(cfg.out / "qasper-cohorts.json", dict(source=URL, sha256=ARCHIVE_SHA, seed=SEED,
         eligible_per_bucket=counts, requests_sha256=digest(path), papers=summary))
    print(json.dumps(dict(requests=len(rows), potential=counts, papers=summary), ensure_ascii=False))


if __name__ == "__main__":
    main()
