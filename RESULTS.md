# Validated V6 Results

All metrics are percentages. Every checkpoint is evaluated against the full
cumulative global candidate set.

```text
checkpoint | eval_task | R@1  | R@3  | R@5  | NDCG@1 | NDCG@3 | NDCG@5 | MRR
-----------+-----------+------+------+------+--------+--------+--------+------
base.pt    | base      | 14.39| 25.23| 30.85| 14.39  | 20.67  | 22.98  | 22.62
task1.pt   | base      | 3.39 | 5.48 | 6.51 | 3.39   | 4.61   | 5.03   | 5.09
task1.pt   | task1     | 35.62| 50.92| 57.27| 35.62  | 44.48  | 47.09  | 45.81
task2.pt   | base      | 1.82 | 2.72 | 3.16 | 1.82   | 2.35   | 2.53   | 2.59
task2.pt   | task1     | 15.33| 23.13| 28.18| 15.33  | 19.84  | 21.92  | 21.97
task2.pt   | task2     | 32.59| 47.90| 54.82| 32.59  | 41.63  | 44.48  | 43.29
task3.pt   | base      | 1.75 | 2.58 | 2.95 | 1.75   | 2.24   | 2.39   | 2.42
task3.pt   | task1     | 14.84| 23.98| 27.59| 14.84  | 20.18  | 21.67  | 21.63
task3.pt   | task2     | 3.32 | 5.92 | 7.89 | 3.32   | 4.83   | 5.63   | 6.46
task3.pt   | task3     | 36.13| 50.46| 56.69| 36.13  | 44.52  | 47.08  | 46.11
```
