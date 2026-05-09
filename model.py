"""
model.py
--------
SEIT-R-FB-FE compartmental ODE model for mental illness dynamics.

State variables:
    S  : Susceptible
    E  : Exposed (early symptoms, undiagnosed)
    I  : Diagnosed
    T  : Treated
    R  : Recovered
    FB : Family burden stress
    FE : Environmental stress burden

Reference:
    Gbodogbe, S.O., Fahad et al. (2025). A Data-Calibrated Multiscale
    Burden-Treatment Model for Serious Mental Illness. Scientific Reports (under review).
"""

import numpy as np
from scipy.integrate import solve_ivp


def seitrl_model(t, y, params):
    """
    Right-hand side of the SEIT-R-FB-FE ODE system.

    Parameters
    ----------
    t : float
        Current time.
    y : list of float
        State vector [S, E, I, T, R, FB, FE].
    params : list of float
        [Pi1, mu, beta, alpha1, alpha2, alpha3, gamma, delta,
         sigma, tau0, alpha, epsilon, Pi2, mu_FB, Pi3, mu_FE]

    Returns
    -------
    list of float : derivatives [dS, dE, dI, dT, dR, dFB, dFE]
    """
    S, E, I, T, R, FB, FE = y
    (Pi1, mu, beta, alpha1, alpha2, alpha3,
     gamma, delta, sigma, tau0, alpha,
     epsilon, Pi2, mu_FB, Pi3, mu_FE) = params

    # Psychosocial force of exposure (not biological transmission)
    lambda_ = beta * (alpha1 * FB + alpha2 * I + alpha3 * FE)

    # Holling Type II treatment saturation
    treatment = (tau0 * I) / (1.0 + alpha * I)

    dS  = Pi1 - lambda_ * S - mu * S
    dE  = lambda_ * S - gamma * E - mu * E
    dI  = gamma * E + sigma * R - treatment - (mu + delta) * I
    dT  = treatment - epsilon * T - (mu + delta) * T
    dR  = epsilon * T - sigma * R - mu * R
    dFB = Pi2 - mu_FB * FB
    dFE = Pi3 - mu_FE * FE

    return [dS, dE, dI, dT, dR, dFB, dFE]


def solve_model(params, y0, t_span, t_eval=None, method='RK45'):
    """
    Integrate the SEIT-R-FB-FE system over a time span.

    Parameters
    ----------
    params : list of float
        Full parameter vector (length 16).
    y0 : list of float
        Initial conditions [S0, E0, I0, T0, R0, FB0, FE0].
    t_span : tuple (t_start, t_end)
        Integration interval.
    t_eval : array-like, optional
        Time points at which to store solution.
    method : str
        ODE solver method (default 'RK45').

    Returns
    -------
    scipy OdeResult
    """
    sol = solve_ivp(
        fun=lambda t, y: seitrl_model(t, y, params),
        t_span=t_span,
        y0=y0,
        t_eval=t_eval,
        method=method,
        rtol=1e-8,
        atol=1e-10,
        dense_output=False
    )
    return sol


def compute_basic_reproduction_number(params):
    """
    Compute the basic reproduction number R0 for the SEIT-R-FB-FE model.

    Derived via the Next Generation Matrix method applied to the I compartment.

    R0 = (beta * alpha2 * S*) / (gamma + mu)  *  gamma / (mu + delta + tau0 / (1 + alpha*I*))

    For a first approximation at DFE (disease-free equilibrium):
        S* = Pi1 / mu,  I* → 0  =>  treatment saturation term → tau0

    Parameters
    ----------
    params : list of float

    Returns
    -------
    float : R0
    """
    (Pi1, mu, beta, alpha1, alpha2, alpha3,
     gamma, delta, sigma, tau0, alpha,
     epsilon, Pi2, mu_FB, Pi3, mu_FE) = params

    S_star = Pi1 / mu
    # At DFE: FB* = Pi2/mu_FB, FE* = Pi3/mu_FE, I*=0
    FB_star = Pi2 / mu_FB
    FE_star = Pi3 / mu_FE

    # Exposure at DFE (I=0)
    lambda_dfe = beta * (alpha1 * FB_star + alpha3 * FE_star)

    # NGM approximation
    R0 = (beta * alpha2 * S_star * gamma) / \
         ((gamma + mu) * (mu + delta + tau0 + lambda_dfe))
    return R0
