import numpy as np

def coverage_with_tau2(mu, std, y_true, tau2: float, z: float = 1.96):
    s = np.sqrt(std**2 + tau2)
    return np.mean((y_true >= mu - z*s) & (y_true <= mu + z*s))

def calibrate_tau2(mu, std, y_true, target: float = 0.95, max_tau2: float = 4.0, tol: float = 1e-4):
    base_cov = coverage_with_tau2(mu, std, y_true, 0.0)
    if base_cov >= target:
        return 0.0
    lo, hi = 0.0, 0.1
    while coverage_with_tau2(mu, std, y_true, hi) < target and hi < max_tau2:
        hi *= 2.0
    hi = min(hi, max_tau2)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        cov = coverage_with_tau2(mu, std, y_true, mid)
        if cov >= target:
            hi = mid
        else:
            lo = mid
        if hi - lo < tol:
            break
    return hi
