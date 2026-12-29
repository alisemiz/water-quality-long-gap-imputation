"""Numerical sensitivity check for the frozen V13d daily-prior objective."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import argparse
from pathlib import Path

import daily_prior_fusion_v13d as daily


def configure():
    original_bindings = daily.bindings
    daily.OUT = daily.ev.ROOT / 'data/interim/modeling/reports/daily_convergence_v13e'
    daily.cf.ITERATIONS = 200
    daily.bindings = lambda: {**original_bindings(), 'sensitivity_script': daily.ev.sha(Path(__file__)),
                            'iteration_limit': 200}


def run():
    daily.run()
    import audit_daily_prior_v13d as audit
    audit.OUT = daily.OUT
    audit.run()
    old = daily.ev.read(daily.ev.ROOT / 'data/interim/modeling/reports/daily_prior_fusion_v13d/scores.json')
    new = daily.ev.read(daily.OUT / 'scores.json')
    keys = ('scenario', 'channel', 'method')
    old_rows = {tuple(r[k] for k in keys): r for r in old['summary']}
    changes = [{**dict(zip(keys, key)), 'nmae_change': r['nmae'] - old_rows[key]['nmae']}
               for r in new['summary'] if (key := tuple(r[k] for k in keys)) in old_rows]
    result = {'old_scores_sha256': daily.ev.sha(daily.ev.ROOT /
              'data/interim/modeling/reports/daily_prior_fusion_v13d/scores.json'),
              'new_scores_sha256': daily.ev.sha(daily.OUT / 'scores.json'),
              'nonconverged_200': sum(not z['converged'] for f in new['folds'] for z in f['optimization'].values()),
              'max_absolute_summary_nmae_change': max(abs(r['nmae_change']) for r in changes),
              'changes': changes, 'scope': 'Numerical sensitivity only. Same objective and folds.'}
    daily.ev.save(daily.OUT / 'sensitivity.json', result)
    print('Maximum nMAE change', result['max_absolute_summary_nmae_change'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['prepare', 'run'])
    stage = p.parse_args().stage
    configure()
    {'prepare': daily.prepare, 'run': run}[stage]()
