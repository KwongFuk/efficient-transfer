"""Extract the LoRA training rows of lehduong/flux_generated (image, caption) into a local manifest.

Rows are identified as '<parquet shard>:<row in shard>'. Only the shards that contain requested rows are
downloaded (through the Hugging Face cache, see HF_HOME). The manifest keeps the order of the row list, which is the
order in which scripts/train_sd35_lora.py consumes them (64 rows per update).

    python scripts/prepare_sd35_data.py --rows configs/sd35_lora_rows.txt --out-dir data/sd35_lora
"""
import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

REPO = 'lehduong/flux_generated'
REVISION = '891b23497fc5e68cee89485de4a9ec1ab77ca7df'
NUM_SHARDS = 271


def read_rows(path):
    rows = []
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        rows.append(json.loads(line) if line.startswith('{') else {'id': line})
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--rows', required=True, help='jsonl with {id[, sha256]} or text with one id per line')
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--manifest-name', default='manifest.jsonl')
    ap.add_argument('--revision', default=REVISION)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    rows = read_rows(a.rows)
    out = Path(a.out_dir)
    (out / 'images').mkdir(parents=True, exist_ok=True)
    wanted = defaultdict(dict)
    for i, r in enumerate(rows):
        shard, row = (int(x) for x in r['id'].split(':'))
        wanted[shard][row] = i
    records = [None] * len(rows)
    for shard in sorted(wanted):
        path = hf_hub_download(REPO, f'data/train-{shard:05d}-of-{NUM_SHARDS:05d}.parquet', repo_type='dataset',
                               revision=a.revision)
        cursor = 0
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=['image', 'caption_caption']):
            for item in batch.to_pylist():
                row, cursor = cursor, cursor + 1
                if row not in wanted[shard]:
                    continue
                i = wanted[shard][row]
                raw = item['image']['bytes']
                digest = hashlib.sha256(raw).hexdigest()
                if rows[i].get('sha256') and rows[i]['sha256'] != digest:
                    raise ValueError(f'image bytes differ for row {rows[i]["id"]}')
                dest = out / 'images' / f'{shard:05d}-{row:05d}.img'
                dest.write_bytes(raw)
                records[i] = {'id': rows[i]['id'], 'image': str(dest.resolve()), 'sha256': digest,
                              'caption': item['caption_caption']}
        print(f'shard {shard}: {len(wanted[shard])} rows', flush=True)
    missing = [rows[i]['id'] for i, r in enumerate(records) if r is None]
    if missing:
        raise ValueError(f'rows not found: {missing[:5]}')
    with open(out / a.manifest_name, 'w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=True) + '\n')
    print(f'wrote {out / a.manifest_name} ({len(records)} rows)')


if __name__ == '__main__':
    main()
