"""Lossless independently addressable BF16 Main KV records for sparse H2D."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
from pathlib import Path
import json
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, jsonl, save
from horizonkv_shared_prefix import Retain

HEAD_DIM = 128
HEADS = 4
ELEMENTS = 2 * HEADS * HEAD_DIM
RAW_BYTES = 2 * ELEMENTS
PACKED_BYTES = 1600
TILE = 64
ESCAPE_START = 1536 + ELEMENTS // TILE
ESCAPES = PACKED_BYTES - ESCAPE_START
SCATTER_START = 1536
SCATTER_ESCAPES = (PACKED_BYTES - SCATTER_START) // 4
DIRECTORY_BLOCK = 64
CAPACITIES = (2048, 4096)


def bf16_words(x):
    import torch
    return x.contiguous().view(torch.int16).numpy().view(np.uint16)


def load_case(root, row, layer, steps):
    import torch
    p = root / "fixtures"
    paths = list(p.glob(f"{row['rid']}_layer{layer:02d}_rank*_history.pt"))
    assert len(paths) == 1, (row["rid"], layer)
    path = paths[0]
    read = lambda file: torch.load(file, weights_only=True, map_location="cpu", mmap=True)
    history = read(path)
    length = int(history["length"])
    assert length == row["prompt_tokens"] + 1
    keys = np.empty((length+steps-1, HEADS, HEAD_DIM), dtype=np.uint16)
    vals = np.empty_like(keys)
    keys[:length] = bf16_words(history["main_k"])
    vals[:length] = bf16_words(history["main_v"])
    name = path.name.removesuffix("history.pt")
    demand, query, topk = [], [], []
    for t in range(steps):
        frame = read(p / f"{name}batchstep{t:03d}.pt")
        current = length + t - 1
        assert frame["steps"] == [t] and int(frame["seq_lens"][0]) == current + 1
        assert frame["request_ids"] == [row["rid"]]
        kv = frame["deltas"][0]
        keys[current] = bf16_words(kv["main_k"])
        vals[current] = bf16_words(kv["main_v"])
        native = frame["topk"][0].numpy().astype(np.int32)
        assert np.all(native <= current) and len(np.unique(native[native >= 0])) == (native >= 0).sum()
        demand.append(np.sort(native[(native >= 0) & (native < current)]))
        query.append(frame["query"][0].clone())
        topk.append(native)
    words = np.concatenate((keys, vals), axis=1).reshape(-1, ELEMENTS)
    return words, demand, query, topk


def load_prediction(root, row, layer, steps, native, width):
    import torch

    files = list((root / "lookahead").glob(
        f"chunk_*_{row['rid']}_target_layer_{layer:02d}_steps_*.pt"
    ))
    assert len(files) == 1, (row["rid"], layer)
    trace = torch.load(files[0], weights_only=True, map_location="cpu", mmap=True)
    assert trace["request_id"] == row["rid"] and trace["target_layer_id"] == layer
    assert trace["source_layer_id"] == layer - 1 and trace["decode_step_ids"] == list(range(steps))
    assert trace["self_token_forced"] and trace["canonical_historical_k_cache"]
    np.testing.assert_array_equal(trace["exact_indices"].numpy(), np.stack(native))
    current = row["prompt_tokens"] + np.arange(steps)
    np.testing.assert_array_equal(trace["valid_counts"].numpy(), current + 1)
    topm = trace["lookahead_indices"].numpy()
    assert topm.shape[1] > width and np.array_equal(topm[:, 0], current)
    predicted = topm[:, 1:width+1]
    assert np.all((predicted >= 0) & (predicted < current[:, None]))
    assert all(len(np.unique(p)) == width for p in predicted)
    scores = trace["exact_scores"].clone()
    for i, pos in enumerate(current):
        scores[i, pos+1:] = -torch.inf
    return predicted, scores


def histograms(words):
    e = (words >> np.uint16(7)) & np.uint16(255)
    return np.array([np.bincount(e[:, h*HEAD_DIM:(h+1)*HEAD_DIM].ravel(), minlength=256)
                     for h in range(2*HEADS)], dtype=np.int64)


def make_table(hist):
    hot = np.argsort(-hist, stable=True, axis=-1)[:, :15]
    return np.pad(hot.astype(np.uint8), ((0, 0), (0, 1)))


def encode(words, table, *, scatter_exceptions=False):
    palette = np.full((2*HEADS,256), 15, dtype=np.uint8)
    np.put_along_axis(palette, table[:, :15], np.broadcast_to(np.arange(15), (2*HEADS,15)), axis=1)
    exponent = ((words >> 7) & 255).astype(np.uint8)
    h = np.arange(ELEMENTS)//HEAD_DIM
    code = palette[h[None,:], exponent]
    exception = code == 15
    per_tile = exception.reshape(len(words), -1, TILE).sum(axis=2)
    num = per_tile.sum(axis=1)
    raw = num > (SCATTER_ESCAPES if scatter_exceptions else ESCAPES)
    sizes = np.where(raw, RAW_BYTES, PACKED_BYTES).astype(np.int32)
    start = np.cumsum(sizes, dtype=np.int64)-sizes
    output = np.zeros(sizes.sum(), dtype=np.uint8)
    low = ((words & 127) | ((words >> 8) & 128)).astype(np.uint8)
    codes = code[:, ::2] | (code[:, 1::2] << 4)
    offsets = np.cumsum(per_tile, axis=1, dtype=np.uint16)-per_tile
    for i, offset in enumerate(start):
        if raw[i]:
            output[offset:offset+RAW_BYTES] = words[i].view(np.uint8)
        else:
            output[offset:offset+ELEMENTS] = low[i]
            output[offset+ELEMENTS:offset+1536] = codes[i]
            if scatter_exceptions:
                fixes = output[offset+SCATTER_START:offset+PACKED_BYTES].view(np.uint16).reshape(-1, 2)
                positions = np.flatnonzero(exception[i])
                fixes[:, 0] = ELEMENTS
                fixes[:num[i], 0] = positions
                fixes[:num[i], 1] = words[i, positions]
            else:
                output[offset+1536:offset+ESCAPE_START] = offsets[i].astype(np.uint8)
                output[offset+ESCAPE_START:offset+ESCAPE_START+num[i]] = exponent[i,exception[i]]
    return output, start | raw, sizes, num


def decode_cpu(data, directory, table, *, scatter_exceptions=False):
    words = np.empty((len(directory),ELEMENTS), dtype=np.uint16)
    h = np.arange(ELEMENTS)//HEAD_DIM
    for i, slot in enumerate(directory):
        offset = slot & ~1
        if slot & 1:
            words[i] = data[offset:offset+RAW_BYTES].view(np.uint16)
            continue
        lo = data[offset:offset+ELEMENTS].astype(np.uint16)
        nibble = data[offset+ELEMENTS:offset+1536]
        code = np.empty(ELEMENTS, dtype=np.uint8)
        code[::2], code[1::2] = nibble & 15, nibble >> 4
        exponent = table[h,code].astype(np.uint16)
        mask = code==15
        if not scatter_exceptions:
            exponent[mask] = data[offset+ESCAPE_START:offset+ESCAPE_START+mask.sum()]
        words[i] = ((lo & 128) << 8) | (exponent << 7) | (lo & 127)
        if scatter_exceptions:
            fixes = data[offset+SCATTER_START:offset+PACKED_BYTES].view(np.uint16).reshape(-1, 2)
            pos, value = fixes[:mask.sum()].T
            words[i, pos] = value
    return words


def block_directory(directory):
    """Replace byte offsets with an aligned base and one raw-row bitmap per block."""
    bases = (directory[::DIRECTORY_BLOCK] & ~1).copy()
    raw = np.zeros(len(bases) * DIRECTORY_BLOCK, dtype=np.uint8)
    raw[:len(directory)] = directory & 1
    masks = np.packbits(raw, bitorder="little").view("<u8")
    return bases, masks


def expand_directory(bases, masks, rows):
    raw = np.unpackbits(masks.view(np.uint8), bitorder="little").reshape(-1, DIRECTORY_BLOCK)
    earlier = np.cumsum(raw, axis=1, dtype=np.int64) - raw
    offset = (bases[:, None] + np.arange(DIRECTORY_BLOCK) * PACKED_BYTES
              + earlier * (RAW_BYTES - PACKED_BYTES))
    return (offset | raw).ravel()[:rows]


def verify_all_bits(table):
    words = np.arange(65536,dtype=np.uint16).reshape(-1,ELEMENTS)
    blob, directory, _, _ = encode(words, table)
    bases, masks = block_directory(directory)
    np.testing.assert_array_equal(expand_directory(bases, masks, len(directory)), directory)
    np.testing.assert_array_equal(decode_cpu(blob, directory, table),words)


def read_capture(root):
    selection = json.loads((root / "selection.json").read_text())
    rows = selection["requests"]
    steps = json.loads((root / "capture-complete.json").read_text())["steps"]
    return rows, tuple(selection["layers"]), steps


def train(task):
    root,row,layer,steps = task
    words, _, _, _ = load_case(root, row, layer, steps)
    return layer, histograms(words)


def workload(task):
    root,row,layer,steps,table=task
    words, demand, _, _ = load_case(root, row, layer, steps)
    payload,offset,size,escapes=encode(words,table)
    bases, masks = block_directory(offset)
    np.testing.assert_array_equal(expand_directory(bases, masks, len(offset)), offset)
    np.testing.assert_array_equal(decode_cpu(payload,offset,table),words)
    out=[]
    for c in CAPACITIES:
        policy=Retain(len(words),c,"lfu4")
        missing,bytes_raw,bytes_rows,bytes_block = 0,0,0,0
        first_misses, first_record_bytes = 0, 0
        # Hypothetical whole-block decoder using exactly the same compressed
        # rows. Ignore its extra headers to give that comparator an advantage.
        page_sum=np.bincount(np.arange(len(words))//64,weights=size).astype(np.int64)
        for t,ids in enumerate(demand):
            miss=np.setdiff1d(ids,policy.resident,assume_unique=True)
            missing+=len(miss)
            bytes_raw+=len(miss)*RAW_BYTES
            bytes_rows+=int(size[miss].sum())
            bytes_block+=int(page_sum[np.unique(miss//64)].sum())
            if t == 0:
                first_misses = len(miss)
                first_record_bytes = int(size[miss].sum())
            policy.commit(ids,t)
        out.append(dict(unit=row["rid"],dataset=row["dataset"],session=row["session"],
                        turn=row["turn"],split=row["split"],layer=layer,capacity=c,
                        prompt_tokens=row["prompt_tokens"],steps=steps,logical_rows=len(words),
                        packed_rows=int((size==PACKED_BYTES).sum()),escape_p99=float(np.quantile(escapes,.99)),
                        misses=missing,raw_bytes=bytes_raw,record_bytes=bytes_rows,
                        first_misses=first_misses,first_record_bytes=first_record_bytes,
                        whole_64row_page_bytes=bytes_block, host_record_bytes=len(payload),
                        host_directory_bytes=offset.nbytes,
                        block_directory_bytes=bases.nbytes + masks.nbytes))
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--workers",type=int,default=10)
    cfg=p.parse_args()
    root,out=cfg.capture.resolve(),cfg.out.resolve()
    out.mkdir(exist_ok=True,parents=True)
    rows,layers,steps=read_capture(root)
    tasks=[(root,row,layer,steps) for row in rows for layer in layers]
    tables={l:np.zeros((2*HEADS,256),dtype=np.int64) for l in layers}
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        for layer,hist in pool.map(train,[x for x in tasks if x[1]["split"]=="calibration"]):
            tables[layer]+=hist
        for layer,hist in tables.items():
            assert np.all(hist.sum(axis=1)>0)
            tables[layer]=make_table(hist)
            verify_all_bits(tables[layer])
        results=list(chain.from_iterable(pool.map(workload,[x+(tables[x[2]],) for x in tasks])))
    export(out/"record-by-turn-layer.csv",results)
    np.savez(out/"tables.npz", **{f"layer{l:02}":v for l,v in tables.items()})
    save(out/"manifest.json",dict(capture=str(root), capture_config_sha=digest(root/"launch.json"),
         selection_sha256=digest(root/"selection.json"), script_sha256=digest(Path(__file__)),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         row_bytes=[PACKED_BYTES,RAW_BYTES],escape_limit=ESCAPES, steps=steps,layers=layers,
         checks="Every captured row plus all 65,536 BF16 bitpatterns reconstruct exactly.",
         tables={l:v.tolist() for l,v in tables.items()}, rows=len(results)))
    print(out,flush=True)


if __name__=="__main__":
    main()
