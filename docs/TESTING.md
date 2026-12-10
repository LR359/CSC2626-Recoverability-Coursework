# Testing and verification

Run commands from the project root. Install `requirements/offline.txt` for processing and statistical checks, and `requirements/learning.txt` for model inference and training checks.

| Command | Verification |
|---|---|
| `python scripts/check_release.py` | Source syntax, asset hashes, processing tests, interface tests and saved-result reproduction |
| `python scripts/coursework.py train --study synthetic` | Finite loss and gradients, plus a parameter update through the recovery network |
| `python scripts/coursework.py demo --study archive --mode replay` | Frozen Transformer inference, causal-input isolation and saved-prediction agreement |
| `python scripts/coursework.py demo --study motorway --mode replay` | Frozen recurrent student and three-check policy selection |

The offline suite has 202 passing tests and seven optional tests that require external datasets. Statistical reproduction checks 2,314 numerical comparisons. Synthetic fixtures test interfaces and learning mechanics; recorded-data replays test inference against frozen examples. Neither constitutes a fresh CARLA execution.

Model checks were run on CPU with Python 3.13, PyTorch 2.8.0 and NumPy 2.5.1. Archive inference uses tolerance 1e-6 against the CPU reference and 1e-3 against saved GPU predictions. Motorway student probabilities use tolerance 1e-5. Dataset and checkpoint hashes must match before replay.

Full training and CARLA execution require the external inputs and simulator environments described in [Data](DATA.md), [Environments](ENVIRONMENTS.md) and [Reproduction](REPRODUCING.md).
