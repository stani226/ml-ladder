\# Titanic Group Leakage \& Calibration Audit



\*\*Claim:\*\* Enforcing a `Ticket`-grouped split (`GroupKFold`) reduces `RandomForest` out-of-fold PR-AUC from `0.8445` to `0.8224` (`-0.0221`), accuracy from `0.8263` to `0.8193` (`-0.0070`), and worsens Brier score from `0.1299` to `0.1359`, whereas `LogisticRegression` is largely invariant on accuracy (`0.7984` vs `0.8002`).



\## Reproduce

```cmd

python -m src.run\_audit --seeds 0,1,2,3,4



