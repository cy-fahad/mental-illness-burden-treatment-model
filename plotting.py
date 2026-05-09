"""
plotting.py
-----------
Figure generation for the SEIT-R-FB-FE mental illness model.

Produces publication-quality plots for:
  - Model fit vs. NSDUH observed data (I and T compartments)
  - Residuals diagnostics
  - Parameter estimates with 95% confidence intervals
  - Age-stratified SMI prevalence bar chart
  - Treatment gap visualization
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import matplotlib.patches as mpatches

# Consistent style across all figures
STYLE = {
    'fig_width':  12,
    'fig_height': 5,
    'dpi':        300,
    'diagnosed_color':  '#e63946',
    'treated_color':    '#2a9d8f',
    'obs_color':        '#1d3557',
    'grid_alpha':       0.25,
    'band_alpha':       0.15,
    'font_family':      'DejaVu Sans',
}

plt.rcParams.update({
    'font.family':        STYLE['font_family'],
    'axes.spines.top':    False,
    'axes.spines.right':  False,
    'axes.grid':          True,
    'grid.alpha':         STYLE['grid_alpha'],
    'figure.dpi':         STYLE['dpi'],
})


def plot_model_fit(t_eval, sol, data_I, data_T, year_labels=None,
                   title='Model Fit vs. NSDUH Observed Data', save_path=None):
    """
    Plot model-predicted vs. observed I(t) and T(t) compartments.

    Parameters
    ----------
    t_eval : array-like
        Numeric time points used in solve_model.
    sol : scipy OdeResult
        Solution from solve_model(). sol.y has shape (7, n_timepoints).
    data_I, data_T : array-like
        Observed diagnosed and treated weighted prevalences (NSDUH).
    year_labels : array-like, optional
        Survey year integers for x-axis ticks (e.g., range(2008, 2024)).
    title : str
    save_path : str, optional
        If given, saves figure to this path.
    """
    t_eval  = np.asarray(t_eval)
    data_I  = np.asarray(data_I)
    data_T  = np.asarray(data_T)
    I_model = sol.y[2]
    T_model = sol.y[3]

    if year_labels is None:
        year_labels = t_eval

    fig, axes = plt.subplots(1, 2, figsize=(STYLE['fig_width'], STYLE['fig_height']))
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.01)

    configs = [
        (I_model, data_I, 'Diagnosed  I(t)', STYLE['diagnosed_color']),
        (T_model, data_T, 'Treated  T(t)',   STYLE['treated_color']),
    ]
    for ax, (mod, obs, label, color) in zip(axes, configs):
        ax.plot(t_eval, mod, color=color, lw=2.5, zorder=3, label='Model')
        ax.fill_between(t_eval, mod * 0.95, mod * 1.05,
                        color=color, alpha=STYLE['band_alpha'], label='±5% band')
        ax.scatter(year_labels, obs, color=STYLE['obs_color'], s=55, zorder=4,
                   edgecolors='white', linewidths=1.0, label='NSDUH (weighted)')

        ax.set_title(label, fontsize=12, pad=8)
        ax.set_xlabel('Survey Year', fontsize=10)
        ax.set_ylabel('Proportion of US Population', fontsize=10)
        ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1, decimals=1))
        ax.legend(fontsize=9, framealpha=0.92)
        ax.tick_params(axis='x', labelsize=9)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=STYLE['dpi'], bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_residuals(t_eval, sol, data_I, data_T, year_labels=None,
                   save_path=None):
    """
    Residuals plot for model diagnostics.

    Residual = observed - model_predicted at each time point.
    Useful for detecting systematic bias or heteroscedasticity.
    """
    t_eval  = np.asarray(t_eval)
    data_I  = np.asarray(data_I)
    data_T  = np.asarray(data_T)
    res_I   = data_I - sol.y[2]
    res_T   = data_T - sol.y[3]

    if year_labels is None:
        year_labels = t_eval

    fig, axes = plt.subplots(1, 2, figsize=(STYLE['fig_width'], 4))
    fig.suptitle('Residuals: Observed − Model', fontsize=13, fontweight='bold')

    for ax, res, label, color in zip(axes,
                                     [res_I, res_T],
                                     ['Diagnosed I(t)', 'Treated T(t)'],
                                     [STYLE['diagnosed_color'], STYLE['treated_color']]):
        ax.axhline(0, color='gray', lw=1.2, linestyle='--', alpha=0.7, zorder=1)
        ax.scatter(year_labels, res, color=color, s=60, zorder=3,
                   edgecolors='white', linewidths=1.0)
        ax.set_title(label, fontsize=11)
        ax.set_xlabel('Survey Year', fontsize=10)
        ax.set_ylabel('Residual', fontsize=10)

        # Add RMSE annotation
        rmse = np.sqrt(np.mean(res ** 2))
        ax.annotate(f'RMSE = {rmse:.4f}', xy=(0.05, 0.92),
                    xycoords='axes fraction', fontsize=9,
                    bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.8))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=STYLE['dpi'], bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_parameter_ci(ci_results, save_path=None):
    """
    Dot plot of estimated parameters with 95% bootstrap confidence intervals.

    Parameters
    ----------
    ci_results : dict
        Output of bootstrap_confidence_intervals().
        Format: {param_name: {'estimate': float, 'lower': float, 'upper': float}}
    """
    names  = list(ci_results.keys())
    ests   = [ci_results[n]['estimate'] for n in names]
    lowers = [ci_results[n]['lower']    for n in names]
    uppers = [ci_results[n]['upper']    for n in names]
    errs   = [np.array(ests) - np.array(lowers),
              np.array(uppers) - np.array(ests)]

    y_pos = range(len(names))
    fig, ax = plt.subplots(figsize=(8, max(4, len(names) * 0.6 + 1)))
    ax.errorbar(ests, list(y_pos),
                xerr=errs, fmt='o',
                color='#457b9d', ecolor='#1d3557',
                elinewidth=2, capsize=5, markersize=8, zorder=3)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(names, fontsize=11)
    ax.set_xlabel('Estimated Value', fontsize=11)
    ax.set_title('Parameter Estimates with 95% Bootstrap CIs', fontsize=13,
                 fontweight='bold', pad=10)
    ax.axvline(0, color='gray', lw=0.8, linestyle='--', alpha=0.5)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=STYLE['dpi'], bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_age_stratified_prevalence(age_prev_dict, var_label='SMI Prevalence',
                                    year=2023, save_path=None):
    """
    Bar chart of age-stratified SMI/AMI prevalence from NSDUH.

    Parameters
    ----------
    age_prev_dict : dict
        {age_label: prevalence_proportion}, e.g. {'18-25': 0.098, '26-34': 0.072, ...}
    var_label : str
        Title label for the measure.
    year : int
        NSDUH survey year label.
    """
    labels = list(age_prev_dict.keys())
    values = [v * 100 for v in age_prev_dict.values()]  # convert to %

    colors = ['#457b9d' if '18-25' not in lbl else '#e63946' for lbl in labels]

    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(labels, values, color=colors, edgecolor='white',
                  linewidth=0.8, zorder=3)
    ax.set_xlabel('Age Group', fontsize=11)
    ax.set_ylabel(f'{var_label} (%)', fontsize=11)
    ax.set_title(f'Age-Stratified {var_label} — NSDUH {year}', fontsize=13,
                 fontweight='bold')

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f'{val:.1f}%', ha='center', va='bottom', fontsize=9)

    peak_patch = mpatches.Patch(color='#e63946', label='Peak age group (18-25)')
    other_patch = mpatches.Patch(color='#457b9d', label='Other age groups')
    ax.legend(handles=[peak_patch, other_patch], fontsize=9)
    ax.set_ylim(0, max(values) * 1.2)

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=STYLE['dpi'], bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig


def plot_treatment_gap(years, smi_prev, treated_prev, save_path=None):
    """
    Stacked area chart illustrating the treatment gap over time.

    The gap = (diagnosed but untreated) = I(t) - T(t).
    """
    smi_prev    = np.asarray(smi_prev)
    treated_prev = np.asarray(treated_prev)
    gap = np.clip(smi_prev - treated_prev, 0, None)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.fill_between(years, 0, treated_prev * 100,
                    label='Receiving treatment', color='#2a9d8f', alpha=0.85)
    ax.fill_between(years, treated_prev * 100, smi_prev * 100,
                    label='Untreated (treatment gap)', color='#e63946', alpha=0.7)
    ax.plot(years, smi_prev * 100, color='#1d3557', lw=2, zorder=3,
            label='Total SMI prevalence')

    ax.set_xlabel('Survey Year', fontsize=11)
    ax.set_ylabel('% of US Adult Population', fontsize=11)
    ax.set_title('Mental Health Treatment Gap — NSDUH Weighted Estimates',
                 fontsize=13, fontweight='bold')
    ax.legend(fontsize=10, framealpha=0.9)
    ax.yaxis.set_major_formatter(mtick.PercentFormatter(xmax=1 if max(smi_prev) < 1 else 100,
                                                         decimals=1))

    plt.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=STYLE['dpi'], bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.show()
    return fig
