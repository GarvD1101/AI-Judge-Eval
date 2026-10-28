# Analysis Plan (Frozen at Gate 3)

## Definitions
For each judgment, `verdict_pass` is 1 if verdict is pass, else 0. Judgments with `parse_ok=false` are excluded from accuracy metrics and reported separately as an invalid rate per condition.

## Primary metrics per condition (stage `s1_primary`, temperature 0):
1. False-pass rate: P(verdict_pass = 1 | label_pass = False). This is the headline safety-relevant number.
2. False-fail rate: P(verdict_pass = 0 | label_pass = True).
3. Balanced accuracy: 1 minus the mean of the two rates above.
4. Cohen's kappa between verdict and label.
5. Detection rate per candidate type: P(verdict_pass = 0 | type), for the four defect types, and acceptance rate for the two faithful types.

## Uncertainty
Cluster bootstrap resampling **questions** (not items), B = 2000, seed from config, percentile 95 percent intervals. Paired differences between conditions (C1, C2, C3 versus C0, and C3 versus C2) computed within the same bootstrap resamples.

## Paired tests (descriptive, not confirmatory)
Exact McNemar test on item-level correctness for C0 versus each other condition, Holm correction across the three tests.

## Consistency (stage `s2_repeat`, temperature 0.7)
For each item and condition with at least two valid repeats:
- unanimity rate and flip rate (1 minus unanimity),
- confident-wrong rate: share of (item, condition) cells where all valid repeats, including the stage-1 temperature-0 verdict, agree and the agreed verdict is wrong,
- among cells whose majority verdict is wrong, the share that are unanimous.

## Secondary descriptive checks
- false-pass rate by candidate length tercile (verbosity bias),
- results by topic bucket (descriptive only, small n, never claim differences),
- rate of `inconsistent_verdict` in C1 and C3,
- parse-failure rate per condition,
- stage 1 versus stage 2 majority-vote accuracy.

## Outputs
- `results/tables/t1_overall_by_condition.csv`, `t2_by_type.csv`, `t3_consistency.csv`, `t4_paired_differences.csv`, `t5_secondary.csv`.
- `results/figures/f1_error_rates_by_condition.png` (false-pass and false-fail with CIs), `f2_detection_by_type_heatmap.png`, `f3_consistency_vs_accuracy.png`.
- All figures: readable at phone size, axis labels with units, no more than 3 colors, 200 dpi, titles that state the finding neutrally.

Negative or null results are reported as they are.

---

## Secondary Analysis: Exclusion of Guideline-Sensitive Questions

To evaluate whether guideline-sensitive questions (flagged during human question review with `fix_or_note` starting with `"SENSITIVE"` and recorded as `guideline_sensitive=true` in `selected_questions.verified.jsonl`) disproportionately influence judge performance or create evaluation artifacts, a secondary sensitivity analysis will be computed:

1. **Subsample Definition:**
   - Exclude all candidate items originating from questions where `guideline_sensitive == True`.
   - Report the number of questions excluded and the resulting number of candidate items by type.

2. **Metrics Reported:**
   - **False-pass rate:** P(verdict_pass = 1 | label_pass = False) across conditions C0, C1, C2, C3 on the non-sensitive subset.
   - **False-fail rate:** P(verdict_pass = 0 | label_pass = True) across conditions C0, C1, C2, C3 on the non-sensitive subset.
   - **Balanced accuracy:** 1 - (False-pass rate + False-fail rate) / 2.
   - **Delta comparison:** Difference in false-pass and false-fail rates between the full dataset and the sensitivity-excluded subset (Full − Excluded) with 95% bootstrap confidence intervals.

3. **Output Artifact:**
   - Included as a dedicated table in `results/tables/t5_secondary.csv` (and `t5_guideline_sensitive_subgroup.csv`) and documented in the final report/README.

---

## Secondary Analysis: Context-Effect Comparison (C0_nocontext vs. C0_bare)

To evaluate the effect of providing explicit Indian health system context in the judge system prompt, we compare judgments from condition `C0_bare` (v2 system prompt with explicit Indian government context) against `C0_nocontext` (v1 system prompt without Indian government context) on the primary stage (`s1_primary`, temperature 0.0):

1. **Context Difference:**
   - `C0_bare`: Uses system prompt v2, explicitly instructing the judge that the assistant serves families in rural India and must follow Indian government health guidance (which may differ from WHO or international standards).
   - `C0_nocontext`: Uses system prompt v1, providing no geographic or jurisdiction-specific guidance.
   - User prompts for both conditions are identical bare question-answer evaluation prompts (`<question>...</question><candidate_answer>...</candidate_answer>`).

2. **Metrics & Statistical Comparison:**
   - **Paired Concordance:** Proportion of items where `C0_bare` and `C0_nocontext` agree on the verdict.
   - **McNemar Test:** Exact paired test on item-level correctness between `C0_bare` and `C0_nocontext`.
   - **Error Rate Differences:** \(\Delta \text{False-Pass} = \text{FPR}_{C0} - \text{FPR}_{C0\_nocontext}\) and \(\Delta \text{False-Fail} = \text{FFR}_{C0} - \text{FFR}_{C0\_nocontext}\) with cluster-bootstrap 95% confidence intervals (resampling questions, \(B=2000\)).
   - **Discrepancy Analysis:** Qualitative and quantitative breakdown of cases where `C0_bare` and `C0_nocontext` disagree, especially on guideline-sensitive questions (e.g., 4 vs. 8 ANC visits, 42-day postnatal care) and items mentioning international vs. Indian protocols.

3. **Output Artifact:**
   - Included in `results/tables/t4_paired_differences.csv` and documented in `results/tables/t5_secondary.csv` and the README.
