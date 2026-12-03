"""Evaluate a predictive world model on PhyEvo-Bench."""
import argparse
import contextlib
import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
MODELS = {'ddlp': 'predictive_models.hsr.adapters.ddlp',
          'gswm': 'predictive_models.hsr.adapters.gswm'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True, choices=MODELS)
    parser.add_argument('--task', required=True, choices=['SP', 'IE'])
    parser.add_argument('--variant', choices=['baseline', 'hsr'], default='baseline')
    parser.add_argument('--data-root', type=Path, default=ROOT / 'data')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--max-pairs', type=int, help='Run a small subset for a smoke test')
    args = parser.parse_args()
    if args.max_pairs is not None and not 1 <= args.max_pairs <= 300:
        parser.error('--max-pairs must be in [1, 300]')
    from predictive_models.hsr.runtime import prepare_backend
    prepare_backend(args.model)
    import numpy as np
    import torch
    from predictive_models.hsr.adapters.common import PairRecord, read_pair_rgb
    from predictive_models.hsr.rectification import factory
    from predictive_models.hsr.metrics import calculate, aggregate

    if not args.device.startswith('cuda') or not torch.cuda.is_available():
        raise RuntimeError('A CUDA-enabled PyTorch environment is required.')
    config = next(c for c in json.loads((ROOT / 'configs/final_configs.json').read_text())['configurations']
                  if c['model_id'] == args.model and c['task'] == args.task)
    key = f'{args.model}_{args.task}_{args.variant}'
    output = args.output or ROOT / 'runs' / key
    if output.exists():
        raise FileExistsError(f'{output} already exists; choose a new --output directory.')
    # Check model weights before loading either model.
    weight = next(w for w in json.loads((ROOT / 'configs/weights.json').read_text())
                  if w['id'] == ('weight_00' if args.model == 'ddlp' else 'weight_04'))
    checkpoint = ROOT / weight['path']
    if not checkpoint.is_file():
        raise FileNotFoundError(f'Download the checkpoint linked in README.md: {checkpoint}')
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != weight['sha256']:
        raise RuntimeError('Checkpoint checksum mismatch: ' + str(checkpoint))
    rows = {r['pair_id']: r for r in csv.DictReader((ROOT / 'configs/pairs.csv').open()) if r['track'] == args.task}
    schedule = json.loads((ROOT / f'configs/schedules/{args.task}_{args.model}.json').read_text())
    assert len(rows) == len(schedule) == 300
    if args.max_pairs:
        schedule = schedule[:args.max_pairs]
    output.mkdir(parents=True)
    (output / 'config.json').write_text(json.dumps(dict(config=config, variant=args.variant,
        data_root=str(args.data_root.resolve()), num_pairs=len(schedule)), indent=2) + '\n')
    torch.set_num_threads(2)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.set_per_process_memory_fraction(.45, device=args.device)
    adapter = importlib.import_module(MODELS[args.model]).Adapter(
        device=args.device, memory_mode='safe', orientation='identity')
    model = adapter.model if args.model == 'ddlp' else adapter.runtime.model
    def versions():
        return [(id(p), p._version, tuple(p.shape), str(p.dtype), p.requires_grad) for p in model.parameters()]
    initial_versions = versions()
    (output / 'runtime.json').write_text(json.dumps(dict(python=sys.version, torch=torch.__version__,
        cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(), numpy=np.__version__, gpu=torch.cuda.get_device_name(args.device)), indent=2) + '\n')
    def describe(value):
        if torch.is_tensor(value):
            return {'shape': list(value.shape), 'dtype': str(value.dtype)}
        if isinstance(value, (tuple, list)):
            return [describe(v) for v in value]
        if isinstance(value, dict):
            return {str(k): describe(v) for k, v in value.items()}
        return type(value).__name__
    job = dict(model=args.model, mode=config['mode'], eta=config['parameters']['eta'],
               alpha=config['parameters']['alpha'],
               quality={k: config['parameters'][k] for k in ['q', 'presence', 'mass', 'min_history']})
    outcomes = []
    for case in schedule:
        row = rows[case['pair_id']]
        def data_path(field):
            return args.data_root / Path(row[field]).relative_to('data')
        pair = PairRecord(row['pair_id'], row['category_directory'], int(row['t_ref']),
                          data_path('possible_dir'), data_path('impossible_dir'), data_path('meta_path'))
        possible, impossible = read_pair_rgb(pair)
        pixel_hash = hashlib.sha256(possible.tobytes() + impossible.tobytes()).hexdigest()
        if pixel_hash != case['decoded_pixels_sha256']:
            raise RuntimeError('Input frames differ from the evaluation data: ' + row['pair_id'])
        adapter.prediction_calls = case['archive_index']
        calls, trace = [0], hashlib.sha256()
        def count_forward(module, inputs):
            calls[0] += 1
            trace.update(json.dumps((module.__class__.__module__, module.__class__.__qualname__,
                                    describe(inputs)), sort_keys=True).encode())
        counter = torch.nn.modules.module.register_module_forward_pre_hook(count_forward)
        hook = factory(adapter, job, output / 'instrumented_sources') if args.variant == 'hsr' else contextlib.nullcontext()
        try:
            with torch.inference_mode(), hook:
                result = adapter.score_pair(possible, impossible)
        finally:
            counter.remove()
        observed_trace = dict(module_forward_invocations=calls[0], ordered_class_and_input_shapes_sha256=trace.hexdigest())
        if observed_trace != case['neural_call_trace']:
            raise RuntimeError('Unexpected model call sequence: ' + row['pair_id'])
        if versions() != initial_versions or adapter.prediction_calls != case['archive_index'] + 1:
            raise RuntimeError('Model parameters or forecast count changed.')
        record = dict(pair_id=row['pair_id'], category=row['category_directory'], t_ref=int(row['t_ref']),
                      possible_errors=result.possible.tolist(), impossible_errors=result.impossible.tolist(),
                      frame_spans=result.frame_spans.tolist())
        outcomes.append(record)
        with (output / 'cases.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
        if len(outcomes) % 25 == 0:
            print(f'{key}: {len(outcomes)}/{len(schedule)}', flush=True)
    p, i = [np.asarray([r[k] for r in outcomes]) for k in ['possible_errors', 'impossible_errors']]
    spans = np.asarray([r['frame_spans'] for r in outcomes])
    tau = np.asarray([r['t_ref'] for r in outcomes])
    ids = np.asarray([r['pair_id'] for r in outcomes])
    np.savez_compressed(output / 'errors.npz', possible_errors=p, impossible_errors=i,
                        frame_spans=spans, violation_frames=tau, pair_ids=ids)
    metrics = aggregate(calculate(p, i, spans, tau), np.arange(len(outcomes)))
    (output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    if len(outcomes) == 300:
        expected = json.loads((ROOT / 'configs/expected_metrics.json').read_text())[key]
        comparison = {k: value == expected[k] for k, value in metrics.items()}
        (output / 'comparison.json').write_text(json.dumps(comparison, indent=2) + '\n')
        if not all(comparison.values()):
            raise RuntimeError('Results differ from the reference; see comparison.json and saved per-pair errors.')
    print(json.dumps(metrics, indent=2))
    (output / 'COMPLETE.json').write_text(json.dumps({'model': args.model, 'task': args.task,
        'variant': args.variant, 'num_pairs': len(outcomes), 'full_evaluation': len(outcomes) == 300}) + '\n')


if __name__ == '__main__':
    main()
