"""Seasonal ridge VAR(1) with a masked Kalman smoother for retrospective gaps."""
import numpy as np


def predict(z, hidden, ridge=.05):
    observed = np.isfinite(z) & ~hidden
    n, d = z.shape
    seasonal = np.zeros((n, d))
    for ch in range(d):
        for slot in range(96):
            ix = np.arange(slot, n, 96)
            vals = z[ix[observed[ix, ch]], ch]
            seasonal[ix, ch] = np.median(vals) if len(vals) >= 3 else 0.
    residual = np.where(observed, z - seasonal, 0.)
    complete = observed.all(axis=1)
    pairs = np.flatnonzero(complete[1:] & complete[:-1]) + 1
    masked_times = np.flatnonzero(hidden.any(axis=1))
    if len(pairs) < 100 or not len(masked_times):
        return seasonal, {'fallback': True, 'complete_pairs': len(pairs)}
    x, y = residual[pairs-1], residual[pairs]
    a = np.linalg.solve(x.T @ x / len(x) + ridge*np.eye(d), x.T @ y / len(x)).T
    radius = float(np.max(np.abs(np.linalg.eigvals(a))))
    if radius > .995: a *= .995 / radius
    errors = y - x @ a.T
    q = errors.T @ errors / len(errors)
    q = .9*q + .1*np.diag(np.diag(q)) + 1e-5*np.eye(d)
    left, right = max(0, int(masked_times[0])-1), min(n-1, int(masked_times[-1])+1)
    length = right-left+1
    means = np.zeros((length, d)); covs = np.zeros((length, d, d))
    prior_means = np.zeros_like(means); prior_covs = np.zeros_like(covs)
    state, cov = np.zeros(d), np.eye(d)
    eye = np.eye(d)
    for k, t in enumerate(range(left, right+1)):
        if k:
            state = a @ state; cov = a @ cov @ a.T + q
        prior_means[k] = state; prior_covs[k] = cov
        idx = np.flatnonzero(observed[t])
        if len(idx):
            cross = cov[:, idx]
            gain = np.linalg.solve(cov[np.ix_(idx, idx)] + 1e-5*np.eye(len(idx)), cross.T).T
            state = state + gain @ (residual[t, idx] - state[idx])
            cov = (eye - gain @ eye[idx]) @ cov
            cov = (cov + cov.T)/2
        means[k] = state; covs[k] = cov
    smooth = means.copy()
    for k in range(length-2, -1, -1):
        gain = np.linalg.solve(prior_covs[k+1].T, (covs[k] @ a.T).T).T
        smooth[k] = means[k] + gain @ (smooth[k+1] - prior_means[k+1])
    prediction = seasonal.copy()
    prediction[left:right+1] += smooth
    return prediction, {'fallback': False, 'complete_pairs': len(pairs), 'spectral_radius_raw': radius}
