"""Run evaluation and HSR, then write a comparison table."""
import argparse
import csv
import json
from pathlib import Path
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', choices=['ddlp', 'gswm'], required=True)
    parser.add_argument('--task', choices=['SP', 'IE', 'both'], default='both')
    parser.add_argument('--variant', choices=['baseline', 'hsr', 'both'], default='both')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-pairs', type=int)
    args = parser.parse_args()
    output = args.output or ROOT / 'runs' / args.model
    if output.exists():
        parser.error('Output already exists; choose a new --output directory.')
    output.mkdir(parents=True)
    rows = []
    tasks = ['SP', 'IE'] if args.task == 'both' else [args.task]
    variants = ['baseline', 'hsr'] if args.variant == 'both' else [args.variant]
    for task in tasks:
        for variant in variants:
            folder = output / f'{task}_{variant}'
            command = [sys.executable, '-B', str(ROOT / 'scripts/evaluate.py'), '--model', args.model,
                       '--task', task, '--variant', variant, '--data-root', str(args.data_root.resolve()),
                       '--output', str(folder.resolve()), '--device', args.device]
            if args.max_pairs is not None:
                command += ['--max-pairs', str(args.max_pairs)]
            subprocess.run(command, check=True, cwd=ROOT, env=dict(os.environ, OMP_NUM_THREADS='2', MKL_NUM_THREADS='2'))
            m = json.loads((folder / 'metrics.json').read_text())
            rows.append(dict(Model={'ddlp': 'DDLP', 'gswm': 'G-SWM'}[args.model], Criterion=task, Variant=variant, Pairs=m['num_pairs'],
                PairAcc=f"{100*m['pairacc']:.2f}", VSA=f"{100*m['vsa']:.2f}", AUC=f"{100*m['auc']:.2f}",
                **{'Loc. MAE': f"{m['localization_mae']:.3f}" if m['localization_mae'] is not None else 'N/A',
                   'SP/IE': f"{100*m['joint_accuracy']:.2f}"}))
    with (output / 'results.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    table = '| ' + ' | '.join(rows[0]) + ' |\n|' + '|'.join(['---'] * len(rows[0])) + '|\n'
    table += '\n'.join('| ' + ' | '.join(map(str, row.values())) + ' |' for row in rows) + '\n'
    (output / 'results.md').write_text(table)
    print(table)


if __name__ == '__main__':
    main()
