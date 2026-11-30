"""WHO 2024 haemoglobin cut-offs (g/dL). Source: WHO Guideline on haemoglobin cutoffs to define anaemia
in individuals and populations (2024), NCBI Bookshelf NBK602185; adult age-band boundaries not verified
against the guideline table (see lab log). Pregnancy status unknown => non-pregnant thresholds."""
import numpy as np


def who2024_threshold(age_years, sex, pregnant=None, trimester=None):
    if age_years is None or (isinstance(age_years, float) and np.isnan(age_years)):
        return np.nan
    if pregnant is True:
        return 10.5 if trimester == 2 else 11.0
    if age_years < 0.5: return np.nan          # no WHO cut-off under 6 months
    if age_years < 2: return 10.5             # 6-23 months (changed in 2024)
    if age_years < 5: return 11.0             # 24-59 months
    if age_years < 12: return 11.5            # 5-11 years
    if age_years < 15: return 12.0            # 12-14 years
    s = str(sex).strip().upper()[:1]
    if s == "M": return 13.0
    if s == "F": return 12.0
    return np.nan


def anemic(hb, thr):
    return np.where(np.isnan(hb) | np.isnan(thr), np.nan, (hb < thr).astype(float))
