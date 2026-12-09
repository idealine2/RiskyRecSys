"""Run RecBole hyperparameter tuning as several parallel processes.

HyperTuning evaluates one trial at a time, so a single run leaves most cores idle.
This splits one parameter of a .test file across N shards, runs run_hyper.py once per
shard with limited BLAS/torch threads, and merges the exported results.

    uv run python launch_hyper.py --model SASRec --split-on learning_rate --jobs 5 --algo exhaustive
"""
import argparse
import datetime as dt
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent
CHOICE = re.compile(r'^(\S+)\s+choice\s+\[(.*)\]\s*$')


def split_top_level(s: str) -> list[str]:
    """Split on commas that are not inside brackets, so nested values like ['text', 'image'] stay whole."""
    values, depth, start = [], 0, 0
    for i, c in enumerate(s):
        if c in '[(':
            depth += 1
        elif c in '])':
            depth -= 1
        elif c == ',' and depth == 0:
            values.append(s[start:i].strip())
            start = i + 1
    values.append(s[start:].strip())
    return [v for v in values if v]


def split_hyper_file(path: Path, split_on: str, jobs: int) -> list[list[str]]:
    """Return one list of .test lines per shard, with `split_on` values dealt out round-robin."""
    lines = [l.rstrip() for l in path.read_text().splitlines() if l.strip()]
    for i, line in enumerate(lines):
        m = CHOICE.match(line)
        if m and m.group(1) == split_on:
            values = split_top_level(m.group(2))
            break
    else:
        sys.exit(f"'{split_on}' is not a `choice` parameter in {path}")
    n = min(jobs, len(values))
    return [lines[:i] + [f"{split_on} choice [{', '.join(values[k::n])}]"] + lines[i + 1:]
            for k in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='ContentBased')
    ap.add_argument('--hyper_file', type=Path, help='default: configs/hypertuning/<model>.test')
    ap.add_argument('--split-on', default='cb_modalities', help='choice parameter to shard')
    ap.add_argument('--jobs', type=int, default=1, help='parallel processes')
    ap.add_argument('--threads', type=int, default=2, help='BLAS/torch threads per process')
    ap.add_argument('--algo', default='random', choices=['exhaustive', 'random', 'bayes'])
    ap.add_argument('--max_evals', type=int, default=12, help='per shard (ignored by exhaustive)')
    ap.add_argument('--new_trials', type=int, help='per shard: train this many combinations not yet done, chosen at random '
                                                   '(use with --resume to extend a finished search; overrides --algo)')
    ap.add_argument('--resume', type=Path, help='shards_<model>_<time> folder of an interrupted run to continue')
    args = ap.parse_args()

    hyper_file = args.hyper_file or ROOT / f'configs/hypertuning/{args.model}.test'
    out_dir = ROOT / 'results/hypertuning'
    if args.resume:
        shard_dir = args.resume.resolve()
        stamp = shard_dir.name.removeprefix(f'shards_{args.model}_')
    else:
        stamp = dt.datetime.now().strftime('%b-%d-%Y_%H-%M-%S')
        shard_dir = out_dir / f'shards_{args.model}_{stamp}'
    shard_dir.mkdir(parents=True, exist_ok=True)

    env = {**os.environ, 'OMP_NUM_THREADS': str(args.threads), 'MKL_NUM_THREADS': str(args.threads),
           'OPENBLAS_NUM_THREADS': str(args.threads), 'VECLIB_MAXIMUM_THREADS': str(args.threads),
           'PYTHONUNBUFFERED': '1'}

    procs = []
    shards = split_hyper_file(hyper_file, args.split_on, args.jobs)
    for k, lines in enumerate(shards):
        shard_file = shard_dir / f'shard{k}.test'
        text = '\n'.join(lines) + '\n'
        if shard_file.exists() and shard_file.read_text() != text:
            sys.exit(f'{shard_file} differs from the current split; use the same --model/--split-on/--jobs/--hyper_file')
        shard_file.write_text(text)
        if args.new_trials:
            (shard_dir / f'shard{k}.done').unlink(missing_ok=True)
        if (shard_dir / f'shard{k}.done').exists():
            print(f'shard {k}: already complete, skipping')
            continue
        log = open(shard_dir / f'shard{k}.log', 'a')
        cmd = [sys.executable, 'run_hyper.py', '--model', args.model, '--hyper_file', str(shard_file),
               '--algo', args.algo, '--max_evals', str(args.max_evals), '--tag', f'_{stamp}_shard{k}',
               '--cache', str(shard_dir / f'shard{k}.jsonl')]
        if args.new_trials:
            cmd += ['--new_trials', str(args.new_trials)]
        print(f'shard {k}: {next(l for l in lines if l.startswith(args.split_on + " "))}')
        procs.append((k, subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))

    print(f'started {len(procs)} processes; logs in {shard_dir}')
    print(f'to continue after an interruption: launch_hyper.py <same args> --resume "{shard_dir}"')
    try:
        while any(p.poll() is None for _, p, _ in procs):
            time.sleep(5)
    except KeyboardInterrupt:
        print('interrupted, terminating shards')
        for _, p, _ in procs:
            p.terminate()
    for _, _, log in procs:
        log.close()

    for k, p, _ in procs:
        if p.returncode == 0:
            (shard_dir / f'shard{k}.done').touch()
    failed = [k for k, p, _ in procs if p.returncode != 0]
    if failed:
        print(f'shards failed: {failed} (see their logs)')

    # RecBole exports plain text (one block per trial), so merging is concatenation
    merged = out_dir / f'{args.model}_{stamp}_merged.csv'
    with open(merged, 'w') as out:
        for k in range(len(shards)):
            # an extended shard exports again with all its trials, so only the newest export counts
            exports = sorted(out_dir.glob(f'{args.model}_*_{stamp}_shard{k}.csv'), key=lambda f: f.stat().st_mtime)
            if exports:
                out.write(exports[-1].read_text())
    print(f'merged results: {merged}')

    for k in range(len(shards)):
        tail = (shard_dir / f'shard{k}.log').read_text().splitlines()
        best = [l for l in tail if l.startswith(('best params', 'best result'))]
        print(f'shard {k}:', *best, sep='\n  ')


if __name__ == '__main__':
    main()
