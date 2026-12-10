# Recoverability-Preserving World Models
### Learning recovery options for safety-critical driving

**Yige Wei · Chao-Hsu Chen · Frederick Wang · Kent Chen**

Avoiding the first obstacle is not enough: an emergency lane change may leave the vehicle unable to stop for the next one. We represent which continuation policies remain feasible, learn to predict that recovery profile, and independently check a shortlist before using it to teach a driving policy.

```mermaid
flowchart LR
 A[Scenario generation and policy search] --> B[CARLA reference checks]
 B --> C[Recovery profiles, sequences and validity masks]
 C --> D[Archive: causal history → direct recovery prediction]
 C --> E[Controlled motorway / pedestrian: learn action-conditioned dynamics]
 E --> F[Imagine continuation outcomes]
 F --> G[Independent reference checking]
 G --> H[Hierarchical imitation and feedback execution]
```

## Key results

- **A complete evidence-to-learning pipeline:** scenario search, native physical checks, compact dataset processing, recurrent and Transformer models, checked teaching and imitation. The archive and controlled experiments are separate populations.
- **Useful history representations:** corrected archive Transformer MAE **0.2166**, versus **0.2402** for the last augmented observation and **0.3844** for policy/task inputs alone. ExtraTrees remains the strong control at **0.2083**. Lower regression error does not establish safer selection.
- **Executed checked imitation:** each learned motorway teacher arm reaches **108/108 supported checked executions**, versus **105/108 raw**, pooling three fits. The fixed-shortlist student also reaches 108/108; the evidence supports the checking pipeline, not learned-ranking superiority.
- **A concrete target-design finding:** constraint-level targets retain distinctions lost by a saturated scalar minimum. The newer 64-context motorway diagnostic reduces remaining-margin MAE **9.0151 → 5.5184**, but checking—not a changed learned shortlist—recovers the lateral choices.

Read the [pipeline guide](docs/PIPELINE.md), [reproduction guide](docs/REPRODUCING.md), and [testing guide](docs/TESTING.md).

## Run in minutes

Use Python 3.12 or 3.13 in a clean environment:

```bash
python -m venv .venv
# Linux/macOS
source .venv/bin/activate
python -m pip install -r requirements/offline.txt
python scripts/coursework.py quickstart
python scripts/coursework.py reproduce --study all --from saved-predictions
```

Quickstart runs the **synthetic** processor smoke (13 runs, 6 profiles, 10 sequences), six simulator-free scenario and search tests, and boundary integration checks. Statistics replay performs 2,314 numerical comparisons on saved accepted evidence without Torch, fitting, or CARLA.

For checkpoint inference and a training smoke test:

```bash
python -m pip install -r requirements/learning.txt
python scripts/coursework.py demo --study archive --mode replay
python scripts/coursework.py demo --study motorway --mode replay
python scripts/coursework.py train --study synthetic
```

Archive replay reconstructs causal input tensors from three held-out histories, loads the selected Transformer checkpoint, and checks 23 predictions. Motorway replay uses the frozen recurrent student and three-check selector on three recorded profiles. These are **recorded-data replays**, not fresh drives. The training command uses the project network and loss with a small configuration on synthetic data.

## Full training and collection

The [reproduction guide](docs/REPRODUCING.md) specifies assets, configurations, seeds, budgets and native collection commands. Full training requires externally supplied frozen inputs; it is intentionally not started by quickstart.

```bash
python scripts/coursework.py train --study archive --config configs/original/mission22_full/direct_archive_v1.json --data-root /path/to/accepted-assets --output /path/to/new-fit --arm T --seed 11
python scripts/train_controlled.py --data-root /path/to/frozen-motorway-inputs --output /path/to/new-motorway-fit --arm equal_label_causal --seed 17
python scripts/coursework.py evaluate --study motorway
```

See [asset instructions](docs/DATA.md) before using those full-data commands. The included examples run without downloads or credentials.

## Repository guide

| Directory | Contents |
|---|---|
| `components/policy_search` | Scenario generation, policy search, CARLA verification, calibration and fixtures |
| `components/data_processing` | Recovery-supervision datasets, validity checks and feature processing |
| `components/learning` | World models, recovery objectives, checked teachers, imitation policies and evaluation |
| `examples` | Shared synthetic fixture; archive and motorway replay assets |
| `configs` | Frozen scientific settings and full-input hash manifests |
| `results/coursework` | Accepted results, saved predictions, registration receipts and figure sources |
| `scripts` | Portable, explicit entry points |
| `docs` | Pipeline, data contracts, environments, testing and provenance |

[Contributors](CONTRIBUTORS.md) · [Licensing](LICENSING.md)
