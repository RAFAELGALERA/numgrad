"""O exemplo dos dígitos é uma base, não só um script: tem de generalizar."""

from examples.train_digits import fit_digits


def test_digits_holdout_clears_ninety_percent():
    result = fit_digits()
    assert result["test_accuracy"] >= 0.90
    assert result["n_test"] == 360
