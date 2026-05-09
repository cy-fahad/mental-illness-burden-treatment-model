"""
preprocessing.py
----------------
NSDUH Public Use File (PUF) data preprocessing for mental illness model calibration.

Handles:
  - Variable extraction using PUF Comparability Charts (2002-2023)
  - Complex survey weight-adjusted prevalence estimation
  - Cross-year time series construction for SMI/AMI/treatment variables
  - Demographic stratification (age groups)

Data Sources:
  - NSDUH PUF 2021-2023: PUFComparability_2023.xlsx
  - NSDUH PUF 2002-2019: ConcatPUFComparability_2019.xlsx
  - Annual NSDUH PUF files (.csv) from SAMHSA: https://www.samhsa.gov/data/

Key Variables Used:
  SMIPY, AMIPY     : SMI/AMI past-year prevalence (comparable 2021-2023)
  AMHTXYR4         : Received MH treatment past year (comparable 2021 only)
  AMHINP2          : Inpatient MH treatment (comparable 2002-2021)
  AMHRX2           : Prescription medication for MH (comparable 2002-2021)
  KSSLR6YR         : K6 distress scale past year
  SPDPSTYR         : Serious psychological distress
  ANALWT2_C        : Person-level analysis weight (NSDUH PUF weight variable)
  VESTR_C          : Variance estimation pseudo-stratum
  VEREP            : Variance estimation pseudo-PSU
"""

import pandas as pd
import numpy as np
import warnings


# ── Variable configuration ────────────────────────────────────────────────────
WEIGHT_VAR  = 'ANALWT2_C'   # Analysis weight (rescaled for PUF)
STRATA_VAR  = 'VESTR_C'     # Pseudo-stratum for variance estimation
PSU_VAR     = 'VEREP'       # Pseudo-PSU

# Variables comparable across 2021-2023 (no comparability break)
SMI_VARS_2023 = ['SMIPY', 'AMIPY', 'SMMIPY', 'MMIPY', 'LMIPY', 'LMMIPY']

# Variables comparable across 2002-2021
TREATMENT_VARS_LEGACY = ['AMHINP2', 'AMHRX2']

# Psychological distress (consistent 2021-2023)
DISTRESS_VARS = ['KSSLR6YR', 'SPDPSTYR', 'WHODASTOTSC', 'SMIPPPY']

# Age variable for demographic stratification (NSDUH recoded age)
AGE_VAR = 'CATAG6'  # 6-category age: 12-17, 18-25, 26-34, 35-49, 50-64, 65+

AGE_LABELS = {
    1: '12-17',
    2: '18-25',
    3: '26-34',
    4: '35-49',
    5: '50-64',
    6: '65+'
}


# ── Core functions ─────────────────────────────────────────────────────────────

def load_puf(filepath, vars_of_interest=None, year=None):
    """
    Load a NSDUH PUF data file (CSV format).

    Parameters
    ----------
    filepath : str
        Path to the annual PUF .csv file.
    vars_of_interest : list of str, optional
        Variable names to retain. If None, loads all columns.
    year : int, optional
        Survey year label to attach.

    Returns
    -------
    pd.DataFrame
    """
    required = [WEIGHT_VAR, STRATA_VAR, PSU_VAR]
    if vars_of_interest:
        cols = list(set(vars_of_interest + required))
    else:
        cols = None

    df = pd.read_csv(filepath, usecols=cols, low_memory=False)

    if year is not None:
        df['YEAR'] = year

    return df


def compute_weighted_prevalence(df, var, weight_col=WEIGHT_VAR,
                                 positive_code=1):
    """
    Compute design-weight-adjusted prevalence for a binary indicator.

    NSDUH binary coding: 1 = Yes (condition present), 2 = No.
    Uses simple Horvitz-Thompson estimator: sum(w_i * y_i) / sum(w_i).

    Parameters
    ----------
    df : pd.DataFrame
    var : str
        Binary indicator variable name.
    weight_col : str
        Analysis weight variable.
    positive_code : int
        Value that indicates the positive outcome (default 1).

    Returns
    -------
    float : Weighted prevalence proportion [0, 1]
    """
    sub = df[[var, weight_col]].dropna()
    if len(sub) == 0:
        return np.nan

    indicator = (sub[var] == positive_code).astype(float)
    return (indicator * sub[weight_col]).sum() / sub[weight_col].sum()


def compute_weighted_prevalence_by_age(df, var, age_var=AGE_VAR,
                                        weight_col=WEIGHT_VAR,
                                        positive_code=1):
    """
    Compute weighted prevalence stratified by NSDUH age category.

    Returns
    -------
    dict : {age_label: prevalence}
    """
    results = {}
    for code, label in AGE_LABELS.items():
        stratum = df[df[age_var] == code]
        prev = compute_weighted_prevalence(stratum, var, weight_col, positive_code)
        results[label] = prev
    return results


def build_annual_timeseries(puf_files, target_vars):
    """
    Build a multi-year time series of weighted prevalence estimates.

    Parameters
    ----------
    puf_files : dict {year: filepath_str}
        Mapping from survey year to PUF file path.
    target_vars : list of str
        Variables to compute prevalences for.

    Returns
    -------
    pd.DataFrame : columns = ['year'] + target_vars
    """
    records = []
    for year, filepath in sorted(puf_files.items()):
        try:
            df = load_puf(filepath, vars_of_interest=target_vars, year=year)
        except FileNotFoundError:
            warnings.warn(f"File not found for year {year}: {filepath}")
            continue

        row = {'year': year}
        for var in target_vars:
            if var in df.columns:
                row[var] = compute_weighted_prevalence(df, var)
            else:
                row[var] = np.nan
                warnings.warn(f"Variable '{var}' not found in {year} PUF.")
        records.append(row)

    return pd.DataFrame(records).set_index('year')


def normalize_to_compartments(timeseries_df, population_col=None,
                               smi_var='SMIPY', treatment_var='AMHTXYR4'):
    """
    Convert weighted NSDUH prevalence estimates to model compartment proportions.

    Maps NSDUH variables to model compartments:
        I(t) ≈ SMIPY (past-year SMI prevalence)
        T(t) ≈ AMHTXYR4 (treated in past year among SMI)
        R(t) ≈ estimated from I - T - untreated burden

    Parameters
    ----------
    timeseries_df : pd.DataFrame
        Output from build_annual_timeseries().
    smi_var : str
        Column representing diagnosed (I compartment).
    treatment_var : str
        Column representing treated (T compartment).

    Returns
    -------
    pd.DataFrame : with columns I_obs, T_obs (proportions)
    """
    out = pd.DataFrame(index=timeseries_df.index)
    out['I_obs'] = timeseries_df[smi_var]
    out['T_obs'] = timeseries_df[treatment_var]

    # Basic sanity: T should not exceed I
    invalid = out['T_obs'] > out['I_obs']
    if invalid.any():
        warnings.warn(
            f"T_obs > I_obs for years: {list(out.index[invalid])}. "
            "Check variable comparability across survey years."
        )
    return out


def check_variable_comparability(comparability_xlsx, variables, puf_years=None):
    """
    Check cross-year comparability of specified NSDUH variables.

    Uses the NSDUH PUF Comparability Chart (Excel file from SAMHSA).
    A comparability code increment indicates a methodological break —
    variables should not be trend-compared across a break.

    Parameters
    ----------
    comparability_xlsx : str
        Path to PUFComparability_2023.xlsx or ConcatPUFComparability_2019.xlsx.
    variables : list of str
        NSDUH variable names to check.
    puf_years : list of str, optional
        PUF year column names (e.g., ['PUF21', 'PUF22', 'PUF23']).

    Returns
    -------
    pd.DataFrame : comparability codes for each variable × year
    """
    raw = pd.read_excel(comparability_xlsx, sheet_name='Comparability', header=None)
    # Header row is row index 3
    header_row = raw.iloc[3, :].tolist()
    df = raw.iloc[4:].copy()
    df.columns = header_row
    df = df.rename(columns={header_row[0]: 'Order', header_row[1]: 'VARIABLE'})
    df = df[df['VARIABLE'].isin(variables)].reset_index(drop=True)

    if puf_years:
        cols = ['VARIABLE'] + [c for c in puf_years if c in df.columns]
        return df[cols]
    return df


# ── Example usage (run as script) ─────────────────────────────────────────────

if __name__ == '__main__':
    import os

    # Example: check comparability of key variables
    xlsx_2023 = 'data/PUFComparability_2023.xlsx'
    key_vars = ['SMIPY', 'AMIPY', 'KSSLR6YR', 'SPDPSTYR', 'AMHTXYR4', 'AMHINP2']

    if os.path.exists(xlsx_2023):
        comp_table = check_variable_comparability(
            xlsx_2023,
            variables=key_vars,
            puf_years=['PUF21', 'PUF22', 'PUF23']
        )
        print("Comparability Check (2021-2023):")
        print(comp_table.to_string(index=False))
        print()
        print("Interpretation: '1' = comparable; NaN = not available; "
              "integer increment = comparability break (do not trend).")
    else:
        print(f"File not found: {xlsx_2023}")
        print("Download NSDUH PUF comparability charts from: "
              "https://www.samhsa.gov/data/data-we-collect/nsduh-national-survey-drug-use-and-health")
