"""Two-sided p-value for a date-shuffled (permutation) test. Standard library only."""


def compute_permutation_pvalue(real_effect, null_effects):
    """Effect-size comparison: count shuffles where |effect| >= |real_effect|.

    Shuffles that failed (None or NaN) are left out of both counts. A real effect that failed
    is an error: NaN compares as False with every shuffle, which would look like the smallest p.
    """
    if real_effect is None or real_effect != real_effect:
        raise ValueError("real_effect is missing (None or NaN): fix the real fit first")
    valid = [e for e in null_effects if e is not None and e == e]  # e != e only for NaN
    n_extreme = sum(1 for e in valid if abs(e) >= abs(real_effect))
    return (n_extreme + 1) / (len(valid) + 1)  # +1 correction avoids p=0
