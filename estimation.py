"""
estimation.py
-------------
Parameter estimation for the SEIT-R-FB-FE mental illness model.

Methods:
  1. Least Squares (LSQ) via differential evolution + local polish
  2. Maximum Likelihood Estimation (MLE) via negative log-likelihood minimization
  3. Bootstrap confidence intervals (residual resampling)

Usage:
  from src.estimation import fit_least_squares, fit_mle, bootstrap_confidence_intervals
"""

import numpy as np
from scipy.optimize import minimize, differential_evolution
from scipy.stats import norm
import warnings

from src.model import solve_model


# ── Parameter bookkeeping ─────────────────────────────────────────────────────

PARAM_NAMES = [
    'Pi1',     # Recruitment rate into S
    'mu',      # Natural death rate
    'beta',    # Baseline exposure rate
    'alpha1',  # Weight of family burden on exposure
    'alpha2',  # Weight of diagnosed on exposure
    'alpha3',  # Weight of environmental burden on exposure
    'gamma',   # Progression rate E → I
    'delta',   # Mental illness-induced death rate
    'sigma',   # Relapse rate R → I
    'tau0',    # Max treatment rate
    'alpha',   # Treatment saturation constant
    'epsilon', # Recovery rate T → R
    'Pi2',     # Family burden generation rate
    'mu_FB',   # Family burden relief rate
    'Pi3',     # Environmental stress generation rate
    'mu_FE',   # Environmental stress relief rate
]

# Parameters estimated from literature (fixed during fitting)
LITERATURE_PARAMS = {
    'mu':    1 / 75,       # Natural death rate (1/average lifespan)
    'delta': 0.001,        # Mental illness-induced mortality (small)
    'mu_FB': 0.20,         # Family burden dissipation rate
    'mu_FE': 0.15,         # Environmental stress dissipation rate
}

# Parameters fitted to NSDUH data (indices in PARAM_NAMES)
FREE_PARAM_INDICES = [2, 3, 4, 5, 6, 8, 9, 11]  # beta,alpha1-3,gamma,sigma,tau0,epsilon
FREE_PARAM_NAMES   = [PARAM_NAMES[i] for i in FREE_PARAM_INDICES]

# Biologically plausible bounds for free parameters
PARAM_BOUNDS = {
    'beta':    (0.01, 2.0),
    'alpha1':  (0.0,  1.5),
    'alpha2':  (0.0,  1.5),
    'alpha3':  (0.0,  1.5),
    'gamma':   (0.05, 1.0),
    'sigma':   (0.01, 0.5),
    'tau0':    (0.05, 1.0),
    'epsilon': (0.05, 1.0),
}


# ── Objective functions ───────────────────────────────────────────────────────

def _assemble_params(free_vals, fixed_params):
    """Merge free (fitted) and fixed (literature) parameters into full vector."""
    params = list(fixed_params)
    for i, idx in enumerate(FREE_PARAM_INDICES):
        params[idx] = free_vals[i]
    return params


def sse_objective(free_vals, fixed_params, y0, t_eval, data_I, data_T):
    """
    Sum of squared errors for I(t) and T(t) compartments.

    Parameters
    ----------
    free_vals : array-like
        Values for free parameters.
    fixed_params : list
        Full parameter vector with fixed values set.
    y0 : list
        Initial conditions.
    t_eval : array-like
        Time points.
    data_I, data_T : array-like
        Observed diagnosed and treated proportions from NSDUH.

    Returns
    -------
    float : SSE
    """
    params = _assemble_params(free_vals, fixed_params)
    try:
        sol = solve_model(params, y0, t_span=(t_eval[0], t_eval[-1]), t_eval=t_eval)
        if not sol.success:
            return 1e12
        I_mod = sol.y[2]  # Diagnosed
        T_mod = sol.y[3]  # Treated
        # Normalized SSE (scale by data range to prevent domination)
        sse = (np.sum((I_mod - data_I) ** 2) / np.var(data_I + 1e-12) +
               np.sum((T_mod - data_T) ** 2) / np.var(data_T + 1e-12))
        return sse
    except Exception:
        return 1e12


def neg_log_likelihood(free_vals, fixed_params, y0, t_eval, data_I, data_T, sigma_obs=None):
    """
    Negative log-likelihood assuming Gaussian observation error.

    data_I[t] ~ Normal(I_model(t), sigma_I^2)
    data_T[t] ~ Normal(T_model(t), sigma_T^2)

    If sigma_obs is None, it is estimated from residuals.
    """
    params = _assemble_params(free_vals, fixed_params)
    try:
        sol = solve_model(params, y0, t_span=(t_eval[0], t_eval[-1]), t_eval=t_eval)
        if not sol.success:
            return 1e12
        I_mod = sol.y[2]
        T_mod = sol.y[3]

        res_I = data_I - I_mod
        res_T = data_T - T_mod

        if sigma_obs is None:
            sig_I = max(np.std(res_I), 1e-8)
            sig_T = max(np.std(res_T), 1e-8)
        else:
            sig_I = sig_T = sigma_obs

        nll = -np.sum(norm.logpdf(res_I, 0, sig_I)) \
              - np.sum(norm.logpdf(res_T, 0, sig_T))
        return nll
    except Exception:
        return 1e12


# ── Main fitting functions ────────────────────────────────────────────────────

def fit_least_squares(data_I, data_T, t_eval, y0, fixed_params,
                      global_search=True, n_local_restarts=5, seed=42):
    """
    Fit model parameters by minimizing the sum of squared errors.

    Strategy:
      1. Global search via differential evolution (avoids local minima).
      2. Local refinement via Nelder-Mead from best global solution.

    Parameters
    ----------
    data_I, data_T : array-like
        NSDUH-derived weighted prevalence for diagnosed and treated.
    t_eval : array-like
        Survey years (numeric, e.g., [2008, 2009, ..., 2023]).
    y0 : list
        Initial conditions [S0, E0, I0, T0, R0, FB0, FE0].
    fixed_params : list
        Full-length parameter vector with literature-derived values set.
    global_search : bool
        Whether to run differential evolution first.
    n_local_restarts : int
        Number of Nelder-Mead restarts from perturbed best solution.
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    dict with keys:
        'params'  : best full parameter vector
        'free'    : best free parameter values
        'sse'     : final SSE
        'result'  : raw scipy OptimizeResult
    """
    np.random.seed(seed)
    t_eval   = np.asarray(t_eval, dtype=float)
    data_I   = np.asarray(data_I, dtype=float)
    data_T   = np.asarray(data_T, dtype=float)
    bounds   = [PARAM_BOUNDS[n] for n in FREE_PARAM_NAMES]
    args     = (fixed_params, y0, t_eval, data_I, data_T)

    best_result = None
    best_sse    = np.inf

    # ── Global search
    if global_search:
        print("Running differential evolution (global search)...")
        de_result = differential_evolution(
            sse_objective,
            bounds=bounds,
            args=args,
            seed=seed,
            maxiter=2000,
            tol=1e-10,
            mutation=(0.5, 1.5),
            recombination=0.9,
            popsize=20,
            workers=-1,
            polish=True,
            init='sobol'
        )
        if de_result.fun < best_sse:
            best_sse    = de_result.fun
            best_result = de_result
        print(f"  DE best SSE: {best_sse:.6f}")

    # ── Local refinement
    print(f"Running {n_local_restarts} Nelder-Mead refinements...")
    x0_base = best_result.x if best_result else \
              np.array([(b[0] + b[1]) / 2 for b in bounds])

    for i in range(n_local_restarts):
        noise = np.random.uniform(0.9, 1.1, size=len(bounds))
        x0 = np.clip(x0_base * noise,
                     [b[0] for b in bounds],
                     [b[1] for b in bounds])
        res = minimize(
            sse_objective, x0=x0, args=args, method='Nelder-Mead',
            options={'maxiter': 10000, 'xatol': 1e-10, 'fatol': 1e-12,
                     'adaptive': True}
        )
        if res.fun < best_sse:
            best_sse    = res.fun
            best_result = res
    print(f"  Final SSE: {best_sse:.6f}")

    best_free   = best_result.x
    best_params = _assemble_params(best_free, fixed_params)

    return {
        'params': best_params,
        'free':   best_free,
        'sse':    best_sse,
        'result': best_result,
    }


def fit_mle(data_I, data_T, t_eval, y0, fixed_params, sigma_obs=None, seed=42):
    """
    Fit model parameters via Maximum Likelihood Estimation (Gaussian errors).

    Parameters match fit_least_squares; returns same dict structure plus 'nll'.
    """
    np.random.seed(seed)
    t_eval  = np.asarray(t_eval, dtype=float)
    data_I  = np.asarray(data_I, dtype=float)
    data_T  = np.asarray(data_T, dtype=float)
    bounds  = [PARAM_BOUNDS[n] for n in FREE_PARAM_NAMES]
    args    = (fixed_params, y0, t_eval, data_I, data_T, sigma_obs)

    print("Running MLE (differential evolution + local polish)...")
    de_result = differential_evolution(
        neg_log_likelihood, bounds=bounds, args=args,
        seed=seed, maxiter=2000, tol=1e-10, workers=-1, polish=True
    )
    best_free   = de_result.x
    best_params = _assemble_params(best_free, fixed_params)

    return {
        'params': best_params,
        'free':   best_free,
        'nll':    de_result.fun,
        'result': de_result,
    }


def bootstrap_confidence_intervals(data_I, data_T, t_eval, y0, fixed_params,
                                    best_free, n_bootstrap=500, ci=0.95, seed=42):
    """
    Residual bootstrap 95% confidence intervals for fitted parameters.

    Algorithm:
      1. Compute residuals from best fit.
      2. Resample residuals (with replacement), add to model predictions.
      3. Re-fit model on each bootstrap sample.
      4. Return empirical percentile intervals.

    Parameters
    ----------
    best_free : array-like
        Estimated free parameter values from fit_least_squares or fit_mle.
    n_bootstrap : int
        Number of bootstrap iterations.
    ci : float
        Confidence level (default 0.95).

    Returns
    -------
    dict : {param_name: {'estimate': float, 'lower': float, 'upper': float}}
    """
    np.random.seed(seed)
    t_eval  = np.asarray(t_eval, dtype=float)
    data_I  = np.asarray(data_I, dtype=float)
    data_T  = np.asarray(data_T, dtype=float)

    # Residuals from best fit
    best_params = _assemble_params(best_free, fixed_params)
    sol = solve_model(best_params, y0, t_span=(t_eval[0], t_eval[-1]), t_eval=t_eval)
    res_I = data_I - sol.y[2]
    res_T = data_T - sol.y[3]

    bounds  = [PARAM_BOUNDS[n] for n in FREE_PARAM_NAMES]
    samples = []

    print(f"Bootstrap CIs ({n_bootstrap} iterations)...")
    for b in range(n_bootstrap):
        idx      = np.random.choice(len(t_eval), size=len(t_eval), replace=True)
        boot_I   = sol.y[2] + res_I[idx]
        boot_T   = sol.y[3] + res_T[idx]
        boot_I   = np.clip(boot_I, 0, 1)
        boot_T   = np.clip(boot_T, 0, 1)
        t_boot   = t_eval  # keep same time points

        args = (fixed_params, y0, t_boot, boot_I, boot_T)
        res  = minimize(
            sse_objective, x0=best_free, args=args, method='Nelder-Mead',
            options={'maxiter': 5000, 'xatol': 1e-9, 'fatol': 1e-11}
        )
        if res.success or res.fun < 1e6:
            samples.append(res.x)

        if (b + 1) % 100 == 0:
            print(f"  Bootstrap iteration {b+1}/{n_bootstrap}")

    samples = np.array(samples)
    alpha_tail = (1 - ci) / 2
    ci_results = {}

    for i, name in enumerate(FREE_PARAM_NAMES):
        est   = best_free[i]
        lower = np.percentile(samples[:, i], alpha_tail * 100)
        upper = np.percentile(samples[:, i], (1 - alpha_tail) * 100)
        ci_results[name] = {'estimate': est, 'lower': lower, 'upper': upper}
        print(f"  {name:10s}: {est:.4f}  [{lower:.4f}, {upper:.4f}]")

    return ci_results


# ── Convenience summary ───────────────────────────────────────────────────────

def print_parameter_table(ci_results):
    """Pretty-print the estimated parameters with CIs."""
    print("\n" + "=" * 60)
    print(f"{'Parameter':<12} {'Estimate':>10} {'95% CI Lower':>14} {'95% CI Upper':>14}")
    print("=" * 60)
    for name, vals in ci_results.items():
        print(f"{name:<12} {vals['estimate']:>10.4f} "
              f"{vals['lower']:>14.4f} {vals['upper']:>14.4f}")
    print("=" * 60)
