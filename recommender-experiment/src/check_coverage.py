"""Report how much of a .test search space is covered by finished trials (the shard*.jsonl caches).

    uv run python check_coverage.py --model ContentBased                      # all shards_ContentBased_* folders
    uv run python check_coverage.py --model ContentBased --shard_dir results/hypertuning/shards_ContentBased_<stamp>

Only `choice` parameters can be enumerated; other types (uniform, loguniform, ...) are skipped
and trials are matched on the choice parameters alone.
"""
import argparse
import ast
import itertools
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).parent


def load_space(path):
    space = {}
    for line in path.read_text().splitlines():
        parts = line.strip().split(' ')
        if len(parts) < 3:
            continue
        name, kind, value = parts[0], parts[1], ''.join(parts[2:])
        if kind == 'choice':
            space[name] = ast.literal_eval(value)
        else:
            print(f'skipping non-choice parameter {name} ({kind})')
    return space


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='SASRec')
    ap.add_argument('--hyper_file', type=Path)
    ap.add_argument('--shard_dir', type=Path, nargs='*', help='default: every results/hypertuning/shards_<model>_*')
    args = ap.parse_args()

    space = load_space(args.hyper_file or ROOT / f'configs/hypertuning/{args.model}.test')
    names = list(space)
    grid = {json.dumps(dict(zip(names, c)), sort_keys=True) for c in itertools.product(*space.values())}
    print(f'search space: {" x ".join(f"{n}={len(v)}" for n, v in space.items())} = {len(grid)} combinations')

    dirs = args.shard_dir or sorted((ROOT / 'results/hypertuning').glob(f'shards_{args.model}_*'))
    done, n_trials, outside = Counter(), 0, 0
    for d in dirs:
        for f in d.glob('shard*.jsonl'):
            for line in f.read_text().splitlines():
                cfg = json.loads(json.loads(line)['key'])
                k = json.dumps({n: cfg.get(n) for n in names}, sort_keys=True)
                n_trials += 1
                if k in grid:
                    done[k] += 1
                else:
                    outside += 1
    print(f'{n_trials} finished trials in {len(dirs)} folder(s); {outside} outside the current space')
    print(f'covered: {len(done)}/{len(grid)} ({100 * len(done) / len(grid):.1f}%); '
          f'duplicates: {sum(c - 1 for c in done.values())}')

    for n in names:  # marginal coverage per value, to spot imbalance
        seen = Counter()
        for k in done:
            seen[json.dumps(json.loads(k)[n])] += 1
        per = len(grid) // len(space[n])
        print(f'  {n}: ' + ', '.join(f'{json.dumps(v)}: {seen[json.dumps(v)]}/{per}' for v in space[n]))


if __name__ == '__main__':
    main()
