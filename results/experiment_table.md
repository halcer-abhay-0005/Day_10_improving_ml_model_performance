# Day 10 experiment table

All deltas are paired on identical dev folds. Positive folds counts the 5 dev folds.

| id | factor | reference | macro_f1_mean | macro_f1_std | delta_mean | delta_std | positive_folds | passes_rule | decision |
|---|---|---|---|---|---|---|---|---|---|
| B0_cnb | reference: Day 9 Complement NB | - | 0.7735 | 0.0328 | - | - | - | - | reference |
| E1_min_df_1 | preprocessing: min_df 1 | B0_cnb | 0.7843 | 0.0286 | 0.0108 | 0.0049 | 5 | True | rejected: failed replication on seed 2025 |
| E2_word_plus_char | preprocessing: word + char grams | B0_cnb | 0.7667 | 0.0351 | -0.0068 | 0.0072 | 1 | False | rejected: negative dev gain |
| E3_text_only | feature ablation: text only | B0_cnb | 0.773 | 0.0333 | -0.0005 | 0.0039 | 3 | False | rejected: no measurable effect |
| E4_cnb_alpha_nested | tuning: CNB alpha (nested) | B0_cnb | 0.7792 | 0.0392 | 0.0057 | 0.0076 | 4 | False | rejected: fails pre-registered rule |
| E5_logreg_c_nested | tuning: logistic C (nested) | B0_cnb | 0.7553 | 0.0206 | -0.0182 | 0.0149 | 0 | False | rejected: below baseline |
| E6_svm_balanced_c1 | model: LinearSVC, balanced | B0_cnb | 0.764 | 0.0348 | -0.0095 | 0.0136 | 1 | False | rejected: balanced weights hurt macro-F1 |
| E7_svm_unweighted_c1 | model: LinearSVC, unweighted, C=1 | B0_cnb | 0.7915 | 0.0276 | 0.018 | 0.0099 | 5 | True | selected on dev + replication; locked test neutral (no proven gain) |
| E8_svm_c_nested | tuning: LinearSVC C (nested) | E7_svm_unweighted_c1 | 0.796 | 0.0273 | 0.0045 | 0.0101 | 1 | False | not adopted: no reliable gain over E7 (sensitivity only) |
| E9_svm_shipping_weight_2 | class weight: shipping x2 | E7_svm_unweighted_c1 | 0.7832 | 0.0316 | -0.0084 | 0.0124 | 1 | False | rejected: rare-class up-weight hurts macro-F1 |
| E10_svm_shipping_boost_1.2 | decision rule: shipping score x1.2 | E7_svm_unweighted_c1 | 0.7863 | 0.0293 | -0.0052 | 0.0093 | 1 | False | rejected for macro-F1; trade-off logged |
