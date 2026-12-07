"""Recover exact token roles for frozen LMSYS-Chat-1M replay prompts."""

import argparse
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from horizonkv_activation_cache import jsonl
from prepare_eviction_agent import render, write_jsonl


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--dataset", required=True, type=Path)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    cfg = p.parse_args()
    expected = defaultdict(list)
    for row in jsonl(cfg.requests):
        if (row["dataset"], row["split"]) == ("LMSYS-Chat-1M", "test"):
            expected[row["session"]].append(row)
    if not expected:
        p.error("No frozen LMSYS test requests")
    tokenizer = AutoTokenizer.from_pretrained(cfg.model, trust_remote_code=True)
    labeled = []
    for path in sorted(cfg.dataset.glob("*.parquet")):
        reader = pq.ParquetFile(path)
        for batch in reader.iter_batches(batch_size=256, columns=["conversation_id", "conversation"]):
            for raw in batch.to_pylist():
                requests = expected.pop(raw["conversation_id"], None)
                if requests is None:
                    continue
                messages = raw["conversation"]
                for row in requests:
                    candidates = [i for i, message in enumerate(messages)
                                  if i // 2 == row["turn"] and message["role"] == "user"]
                    for index in candidates:
                        prompt = messages[:index + 1]
                        ids, regions = render(tokenizer, prompt, [i // 2 for i in range(len(prompt))],
                                              tools=None)
                        if ids == row["input_ids"]:
                            break
                    else:
                        raise ValueError(f"Tokenization differs from frozen input {row['source_rid']}")
                    labeled.append(dict(row, rid=row["source_rid"], segments=regions))
            if not expected:
                break
        if not expected:
            break
    if expected:
        raise ValueError(f"Missing {len(expected)} frozen conversations")
    write_jsonl(cfg.out, labeled)
    print(f"Matched and labeled {len(labeled)} exact frozen chat prompts")


if __name__ == "__main__":
    main()
