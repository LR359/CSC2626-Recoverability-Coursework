# Environments

Offline processing/statistics: Python 3.12–3.13, NumPy, pytest. Model replay: PyTorch CPU is sufficient; training smoke uses the small GRU architecture. Plot generation additionally uses Matplotlib. See `requirements/` for tested-compatible major ranges; the validation record records the exact workstation versions, rather than claiming every version in those ranges was tested.

Full accepted archive training uses PyTorch 2.8/CUDA 12.8 on the RTX 5090, BF16 forward with FP32 losses, registered AdamW and fixed paired schedules. Full controlled model fitting retains its original CUDA settings, seeds and 600-update budgets.

Native scenario collection declares CARLA 0.9.15/Python 3.10. The ScenarioRunner source declares CARLA 0.9.16/Python 3.12; that simulator is not needed for `wmdata`. Controlled studies retain the version recorded in each accepted registration. Do not install one CARLA wheel and assume it qualifies every source.

Surrogate fixtures and physical CARLA execution must use separate processes: the surrogate deliberately installs fake simulator modules. Neither quickstart nor cached replay contacts a CARLA server. No new simulator compatibility or physical qualification is claimed by this release.
