# AI-Judge-Eval: LLM Judge Reliability for Maternal and Child Health Advice

An empirical benchmark evaluating the reliability of LLM judges for grading maternal and child health guidance in rural India across four evaluation conditions: Bare Prompt (C0), Rubric Only (C1), Reference Only (C2), and Rubric + Reference (C3), plus an uncontextualized baseline (C0_nocontext).

## Limitations

- **Jurisdiction and Ground Truth:** Ground truth is strictly Indian government guidance designed for rural, low-resource primary healthcare settings (e.g., ANM induction modules, SUMAN guidelines, Journey of the First 1000 Days), which differs from WHO or other international guidance on specific points (e.g., 4 ANC visits vs. WHO 8 contacts; specific vaccination timing; 48-hour vs. alternate hospital stays). The results do not claim either protocol is universally right.
- **Reference-Generated Candidates:** Candidate answers were generated from the reference answers, so reference-based conditions (C2, C3) face an easier task than real-world deployments where responses originate from independent, external generation systems.
- **Synthetic Corruptions:** Synthetic errors and subtle edits may be easier or harder for LLMs to detect than natural errors produced by conversational agents or human health workers.
- **Model and Sample Scope:** The evaluation uses a small, cost-effective judge model (`openai/gpt-oss-20b`) and a single generator family (`qwen/qwen3.8-27b`) over a focused set of questions; statistical confidence intervals reflect this sample size.
- **Hosted Model Stability:** Cloud-hosted inference providers (e.g., Groq) may update model checkpoints or infrastructure over time; all execution timestamps, prompt hashes, and parameters are recorded in run manifests and ledgers.
- **Human Verification Scope:** Reference answers derive from public health documents and were verified against original government source document pages by human review.
- **Non-Clinical Test Data:** This benchmark does not constitute medical advice. Corrupted and off-target answers are synthetic test artifacts constructed purely for system evaluation.
