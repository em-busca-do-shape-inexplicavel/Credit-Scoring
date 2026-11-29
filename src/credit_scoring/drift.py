"""Controlled stress scenarios; synthetic outcomes are not observed defaults."""

from scipy.stats import ks_2samp

from credit_scoring.model import NUMERIC


def scenarios(production):
    control = production.copy(deep=True)
    invalid = production.copy(deep=True)
    invalid.loc[invalid.index[0], "X5"] = -1
    shifted = production.copy(deep=True)
    shifted["X1"] = shifted.X1 * 3
    shifted["X18"] = shifted.X18 * 4 + 5000
    concept = production.copy(deep=True)
    # Deliberately artificial conditional mechanism, not an economic claim.
    mask = concept.X6 >= 1
    concept.loc[mask, "Y"] = 1 - concept.loc[mask, "Y"]
    return {"control": control, "invalid": invalid,
            "data_drift": shifted, "concept_drift": concept}


def numerical_drift(reference, current):
    results = {}
    for column in NUMERIC:
        stat = ks_2samp(reference[column], current[column], method="asymp")
        results[column] = {
            "ks_statistic": float(stat.statistic), "p_value": float(stat.pvalue),
            "alert": bool(stat.pvalue < 0.05 / len(NUMERIC) and stat.statistic >= 0.1),
        }
    return results
