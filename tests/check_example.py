"""Synthetic regression check for exposure duplication after a claim join."""
from math import isclose
book = [(0.5, [200,300]), (1.0, [])]
exposure = sum(t for t, payments in book)
count = sum(len(payments) for t, payments in book)
loss = sum(sum(payments) for t, payments in book)
frequency = count / exposure
severity = loss / count
assert isclose(exposure, 1.5)
assert isclose(frequency*severity, 500/1.5)
wrong_exposure = sum(t * max(len(payments),1) for t,payments in book)
assert isclose(loss / wrong_exposure, 250)
print(f"Cost per vehicle-year {loss/exposure:.2f}. Duplicated exposure gives {loss/wrong_exposure:.2f}.")
