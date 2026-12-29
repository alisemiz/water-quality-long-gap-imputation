"""Independently replay V5 point scores and verify source/context bindings."""
from datetime import datetime

import numpy as np
import torch

import physical_event_hybrid_v5 as e


def main():
    cfg = e.read(e.CFG); m = e.verify(); receipt = e.read(e.OUT / 'fit_receipt.json')
    assert e.digest(e.OUT / 'residual.pt') == receipt['checkpoint_sha256']
    ctx = e.read(e.OUT / 'context_diagnostics.json')
    assert ctx['checkpoint_sha256'] == receipt['checkpoint_sha256']
    for name, h in ctx['forecast_hashes'].items():
        assert e.digest(e.OUT / name) == h
    pages = 0
    for name, h in m['source_manifests'].items():
        p = e.ROOT / name; assert e.digest(p) == h
        for page in e.read(p)['pages']:
            assert e.digest(p.parent / page['file']) == page['sha256']; pages += 1
    embargo = cfg['embargo_days'] * 86400
    intervals = e.old_intervals()
    for w in m['windows']:
        start = datetime.fromisoformat(w['start_utc']).timestamp(); length = w['days'] * 86400
        for sid, old_start, old_length in intervals:
            if sid == w['station']:
                assert start + length + embargo <= old_start or old_start + old_length + embargo <= start
        intervals.append((w['station'], start, length))
    centers, scales, weights, alpha, _ = e.v4.environment()
    state = torch.load(e.OUT / 'residual.pt', map_location='cpu', weights_only=True)
    wgt = state['linear.weight'].numpy().reshape(-1); bias = state['linear.bias'].numpy().item()
    scores = e.read(e.OUT / 'scores.json')
    lookup = {(r['window'], r['fraction'], r['channel']): r['nmae'] for r in scores['rows'] if r['method'] == 'v5'}
    replayed = 0; max_error = 0.0
    for w in m['windows']:
        with np.load(e.OUT / 'windows' / f'{w["id"]}.npz', allow_pickle=False) as f:
            z = (f['values'] - centers) / scales
        for frac in cfg['fractions']:
            with np.load(e.OUT / f'forecasts/{w["id"]}_{frac:.1f}.npz', allow_pickle=False) as f:
                x, a, y, c, t = (f[k] for k in ('experts', 'anchor', 'target', 'channel', 'time'))
            mask = np.zeros_like(z, dtype=bool); mask[t, c] = True
            base = a + alpha[c] * ((weights[c].T * x).sum(axis=0) - a)
            pos = np.zeros(len(t)); span = np.zeros(len(t))
            for ch in range(5):
                sel = c == ch; ts = t[sel]; length = int(ts.max() - ts.min() + 1)
                pos[sel] = 2 * (ts - ts.min()) / max(1, length - 1) - 1; span[sel] = length / 2880
            visible = ~mask
            feats = np.column_stack([np.clip(x.T, -8, 8), np.clip(a, -8, 8), np.clip(base, -8, 8),
                np.clip(np.where(visible[t], z[t], 0), -8, 8), visible[t].astype(float), np.eye(5)[c], pos, span]).astype('float32')
            pred = base + receipt['selected_shrink'] * cfg['residual_cap_iqr'] * np.tanh(feats @ wgt + bias)
            for ch in cfg.get('hard_nonnegative_channels', [1, 2, 4]):
                sel = c == ch; pred[sel] = np.maximum(pred[sel], -centers[ch] / scales[ch])
            for ch in range(5):
                value = float(np.abs(pred[c == ch] - y[c == ch]).mean())
                error = abs(value - lookup[(w['id'], frac, e.CODES[ch])]); max_error = max(max_error, error)
                assert error < 2e-6; replayed += 1
    e.save(e.OUT / 'replay_verification.json', {'status': 'passed', 'source_pages_verified': pages,
        'v5_channel_scores_replayed': replayed, 'max_nmae_difference': max_error,
        'prior_and_current_window_embargo_verified': True, 'context_files_verified': len(ctx['forecast_hashes']),
        'scores_sha256': e.digest(e.OUT / 'scores.json'), 'independent_final': False})
    print('Replayed', replayed, 'V5 scores; verified', pages, 'source pages')


if __name__ == '__main__':
    main()
