# Physics Benchmark — Summary

Generated 2026-08-31 09:20

- Questions: **50**
- Models compared: **7**
- Runs per model: **1**
- Judge: **nemotron-3-super-120b-a12b**
- Graded responses: **350** of 350 (0 ungraded)

## Leaderboard

Ranked by macro accuracy (each standard weighted equally).

| rank | model                   | macro_accuracy | micro_accuracy | wilson_low | wilson_high | rubric_mean | refusal_rate | mean_latency_s |
|------|-------------------------|----------------|----------------|------------|-------------|-------------|--------------|----------------|
| 1    | gpt-oss-120b            | 0.96           | 0.96           | 0.8654     | 0.989       | 0.98        | 0.0          | 4.23           |
| 2    | nemotron-3-nano-30b-a3b | 0.94           | 0.94           | 0.8378     | 0.9794      | 0.96        | 0.0          | 5.39           |
| 3    | gpt-oss-20b             | 0.92           | 0.92           | 0.8116     | 0.9685      | 0.97        | 0.0          | 3.56           |
| 4    | gemma-4-31b-it          | 0.88           | 0.88           | 0.762      | 0.9438      | 0.93        | 0.0          | 1.46           |
| 5    | llama-3.3-70b-instruct  | 0.86           | 0.86           | 0.7381     | 0.9305      | 0.92        | 0.0          | 5.78           |
| 6    | gemma-3-27b-it          | 0.82           | 0.82           | 0.692      | 0.9023      | 0.91        | 0.0          | 5.25           |
| 7    | granite-3.3-8b-instruct | 0.68           | 0.68           | 0.5419     | 0.7924      | 0.83        | 0.0          | 1.55           |

## Accuracy by question type

| qtype      | gemma-3-27b-it | gemma-4-31b-it | gpt-oss-120b | gpt-oss-20b | granite-3.3-8b-instruct | llama-3.3-70b-instruct | nemotron-3-nano-30b-a3b |
|------------|----------------|----------------|--------------|-------------|-------------------------|------------------------|-------------------------|
| applied    | 0.6            | 0.85           | 0.9          | 0.8         | 0.6                     | 0.75                   | 0.85                    |
| conceptual | 0.933          | 0.867          | 1.0          | 1.0         | 0.733                   | 0.867                  | 1.0                     |
| vocab      | 1.0            | 0.933          | 1.0          | 1.0         | 0.733                   | 1.0                    | 1.0                     |

## Weakest standards for the top model (gpt-oss-120b)

| standard | n  | accuracy |
|----------|----|----------|
| PS2-2    | 10 | 0.9      |
| PS2-5    | 10 | 0.9      |
| PS2-3    | 10 | 1.0      |
| PS2-1    | 10 | 1.0      |
| PS2-4    | 10 | 1.0      |

## Statistical significance

3 of 21 model pairs differ significantly (McNemar, Holm-corrected, alpha = 0.05).

| model_a                 | model_b                 | acc_a | acc_b | p_holm |
|-------------------------|-------------------------|-------|-------|--------|
| gpt-oss-120b            | granite-3.3-8b-instruct | 0.96  | 0.68  | 0.0026 |
| granite-3.3-8b-instruct | nemotron-3-nano-30b-a3b | 0.68  | 0.94  | 0.0049 |
| gpt-oss-20b             | granite-3.3-8b-instruct | 0.92  | 0.68  | 0.0093 |

---

Full tables are in this directory as CSVs. Start with `leaderboard.csv`, then `error_analysis.csv` to see what the models actually got wrong.