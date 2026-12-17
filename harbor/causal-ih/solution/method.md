# Reference solution: joint DAS at the decision token

Frozen artifacts from `organizer/benchmark_runner/reference_baseline.sh <model> joint_das <layer> decision 1200`
in https://github.com/htlou/CausalIH: one joint distributed-alignment-search rotation per model and budget at the
decision token (Qwen3-8B layer 24, Llama-3.1-8B-Instruct layer 14), with latent dimensions split across H, P_A
and P_B. Recorded scores: 0.114 gated on the development split, 0.109 on the hidden splits (causal 0.172 / 0.163).
