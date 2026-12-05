"""Summarize observed training telemetry and phase-specific timings."""
import csv
from datetime import datetime
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from round_common import ROOT, read_json, write_json


def telemetry(path):
    samples, unparsed = [], 0
    with path.open(encoding='utf-8-sig') as stream:
        for row in csv.reader(stream, skipinitialspace=True):
            try:
                stamp = datetime.strptime(row[0], '%Y/%m/%d %H:%M:%S.%f')
                values = [float(x) if x.strip() not in ('[N/A]', 'N/A') else None for x in row[1:]]
                if len(values) != 4:
                    raise ValueError('Invalid columns')
                samples.append([stamp, *values])
            except (ValueError, IndexError):
                unparsed += 1
    covered = joules = 0.
    for previous, current in zip(samples, samples[1:]):
        seconds = (current[0] - previous[0]).total_seconds()
        if 0 < seconds <= 1.5 and previous[1] is not None and current[1] is not None:
            covered += seconds
            joules += 0.5 * seconds * (previous[1] + current[1])
    peaks = [max((r[i] for r in samples if r[i] is not None), default=None) for i in range(1, 5)]
    return {'samples': len(samples), 'unparsed_lines': unparsed, 'energy_covered_s': covered,
            'board_energy_Wh': joules / 3600 if covered else None, 'board_peak_watts': peaks[0],
            'utilization_peak_percent': peaks[1], 'whole_gpu_memory_peak_mib': peaks[2],
            'temperature_peak_celsius': peaks[3]}


def total_runs(rows):
    result = {key: sum(r[key] for r in rows) for key in
              ('targets', 'natural_targets', 'role_digits', 'lookup_digits', 'train_s', 'run_s', 'cpu_s', 'steps')}
    result.update({key: max(r[key] for r in rows) for key in ('cuda_peak', 'cuda_reserved_peak', 'rss_peak')})
    result['tokens_per_training_second'] = result['targets'] / result['train_s']
    result['runs'] = len(rows)
    return result


def main():
    runs = {f.parent.name: read_json(f) for f in sorted((ROOT / 'Experiments/runs').glob('*/summary.json'))}
    tele = {tag: telemetry(ROOT / 'Logs' / f'{tag}-gpu.csv') for tag in runs}
    changes = {}
    for tag in runs:
        with (ROOT / 'Logs' / f'{tag}.jsonl').open(encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        changes[tag] = {f'{name}_{metric}': statistics.fmean(r[metric] for r in part)
                        for name, part in (('first32', rows[:32]), ('last32', rows[-32:]))
                        for metric in ('token_nll', 'loss', 'lookup_digit_nll')}
        if rows[0]['role_digit_nll'] is not None:
            changes[tag].update({name + '_role_digit_nll': statistics.fmean(r['role_digit_nll'] for r in part)
                                 for name, part in (('first32', rows[:32]), ('last32', rows[-32:]))})
    evaluations = {}
    for stage in ('gate', 'transfer'):
        scores = [read_json(p) for p in (ROOT / 'Experiments' / stage).glob('*/summary.json')]
        if scores:
            evaluations[stage] = {'models': len(scores), 'items': sum(r['raw_item_count'] for r in scores),
                'blind_freeze_s': sum(r['timing']['freeze_seconds'] for r in scores),
                'gpu_forward_and_probability_s': sum(r['timing']['forward_and_probability_seconds'] for r in scores),
                'join_score_write_s': sum(r['timing']['scoring_and_output_seconds'] for r in scores)}
    samples = read_json(ROOT / 'Reports/generation.json')
    artifacts = {}
    for directory in ('Data', 'src', 'Models', 'Logs', 'Experiments'):
        files = [p for p in (ROOT / directory).rglob('*') if p.is_file() and '__pycache__' not in p.parts]
        artifacts[directory] = {'files': len(files), 'bytes': sum(f.stat().st_size for f in files)}
    powers = [r['board_energy_Wh'] for r in tele.values() if r['board_energy_Wh'] is not None]
    board_peaks = [r['whole_gpu_memory_peak_mib'] for r in tele.values() if r['whole_gpu_memory_peak_mib'] is not None]
    temperatures = [r['temperature_peak_celsius'] for r in tele.values() if r['temperature_peak_celsius'] is not None]
    output = {'hardware': read_json(ROOT / 'Experiments/freeze.json')['hardware'], 'evaluations': evaluations,
              'training_loss_by_run': changes,
              'formal_training': total_runs([v for v in runs.values() if v['recipe'] != 'lookup-only']),
              'all_optimized_backbones': total_runs(list(runs.values())), 'telemetry_by_run': tele,
              'training_telemetry': {'integrable_runs': len(powers), 'observed_board_Wh': sum(powers) if powers else None,
                'coverage_s': sum(t['energy_covered_s'] for t in tele.values()),
                'whole_gpu_peak_mib': max(board_peaks, default=None), 'max_celsius': max(temperatures, default=None)},
              'fixed_generation': {'prompts': len(samples), 'decode_steps': sum(x['measured_generated_steps'] for x in samples),
                              'timed_decode_s': sum(x['measured_decode_seconds'] for x in samples)},
              'probe_resources': {}, 'artifacts': artifacts,
              'energy_scope': 'Whole-board during logged backbone training runs only, no idle subtraction. Integrate adjacent power readings up to 1.5 s apart; do not extrapolate. No wall-plug meter.'}
    for path in (ROOT / 'Experiments/name_probe').glob('*/summary.json'):
        data = read_json(path)
        output['probe_resources'][path.parent.name] = data.get('resources', data.get('arms', {}))
    write_json(ROOT / 'Reports/resources.json', output)
    print('Resource accounting for', len(runs), 'backbone runs and', len(evaluations), 'evaluation phases.')


if __name__ == '__main__':
    main()
