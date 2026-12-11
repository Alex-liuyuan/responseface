"""Restore the original shared first-turn response ledger for live evaluation."""
import argparse
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def prepare(tag, out):
    manifest = json.loads((ROOT / 'raw/frozen/PROTOCOL.json').read_text())
    protocol = json.loads((ROOT / 'raw' / tag / 'protocol.json').read_text())
    manifest['role_model'] = protocol['role_model']
    out.mkdir(parents=True, exist_ok=False)
    seen = set()
    with gzip.open(ROOT / 'raw' / tag / 'first.jsonl.gz', 'rt') as records:
        for line in records:
            row = json.loads(line)
            index, variant = row['index'], row['variant']
            fingerprint = manifest['panel'][index]['input'][variant]
            if row['files']['FIRST.json']['state']['input_sha256'] != fingerprint or (index, variant) in seen:
                raise ValueError(f'Invalid draft at {index}/{variant}')
            seen.add((index, variant))
            directory = out / 'first' / f'{index:04d}' / f'row_{variant:02d}'
            for name, value in row['files'].items():
                target = (directory / name).resolve()
                if not target.is_relative_to(directory.resolve()):
                    raise ValueError('Invalid ledger path')
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(json.dumps(value, ensure_ascii=False) + '\n')
    if len(seen) != sum(len(entry['input']) for entry in manifest['panel']):
        raise ValueError('Incomplete draft cache')
    (out / 'PROTOCOL.json').write_text(json.dumps(manifest) + '\n')
    print(f'{len(seen)} verified original drafts for {manifest["role_model"]}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag', choices=('35', '36'))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    prepare(args.tag, args.out)
