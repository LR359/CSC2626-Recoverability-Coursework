# Mission 18 architecture and information contract

The input is a history of structured delivered observations and already applied
controls. It includes ego proprioception, public map position, track memory,
capture/delivery age, the observed signal state, and the declared prefix and
forecast horizon. The realized pedestrian mode, release clock, future controls
and undelivered captures are not input features. The finite-mode baseline uses
the declared map/actor-law structure and a TRAIN-estimated release-time mean;
it does not receive the test world's release setting or realized mode.

Each profile predictor has separate readouts for two questions:

- **Physical outcome:** what happens in the realized physical world, evaluated
  probabilistically under the declared balanced two-mode experiment.
- **Robust recovery:** whether the response satisfies the full reference contract
  across all modes compatible with the observations delivered at the decision.

These targets have separate masks. An unmatched counterfactual prefix cannot
supply a learning target just because its trajectory has a valid physical outcome.
The scalar control predicts robust support of nominal continuation only.

The recurrent summary has 64 units. Stochastic models add a 16-dimensional
diagonal-Gaussian latent, an action-conditioned predictive prior, an
observation-conditioned posterior and posterior/prior KL training. Recovery
readouts predict Gaussian margin distributions, Bernoulli support probabilities
and progress. All profile arms receive the same physical and robust labels.
Deterministic latent models also have probabilistic readouts; stochasticity is
not claimed merely because a head predicts variance.

Original-cue forecasts propagate only the prescribed prefix. They do not simulate
each continuation for the entire 28 seconds internally: the later recovery heads
estimate those complete continuation outcomes. Independent CARLA branches supply
the full-trajectory references. Later posterior readouts use actual newly delivered
history and are reported separately from prospective cue forecasts.

Imagined feedback uses a 100 ms approximation of public following geometry and
the prescribed braking pulse. It recomputes virtual actions from predicted
feedback, with detached controller calculations and differentiable neural state
transitions. It is not an exact reconstruction of the physical 50 Hz NativeTracker.
The same feedback approximation is used by deterministic and stochastic causal
arms. The finite-mode control propagates both declared pedestrian laws through
an approximate occlusion/delivery model and trains its own recurrent readout.
Its structural knowledge makes it a strong baseline, not an equal-capacity
neural transition ablation.

Stochastic versus deterministic is the primary latent comparison. Full versus
stochastic adds the observed-successor profile-distance objective with weight
0.1. Direct and finite-mode systems do not receive all causal auxiliary losses;
comparisons with them are complete-system comparisons. The no-terminal arm,
when its TRAIN gate passes, removes terminal contributions from both robust and
physical recovery targets, including support labels. Progress and dynamics remain
shared objectives; complete terminal checks remain in evaluation.

The prospective inference service must write a forecast before CARLA advances
from the original cue. It writes a separate posterior diagnostic at the later
query. Content-addressed requests contain only the public tensors. Native video
shows physical truth; that truth must not be presented as the model's observation.

Samples and probabilities are predictions, not robust certificates. Independent
mode checks remain necessary for the checked-selection benchmark. This study
does not add a new imitation/student execution matrix or establish real-world
uncertainty calibration.

```mermaid
flowchart LR
    H[Delivered history and past controls at cue] --> E[64-unit GRU and 16D latent posterior]
    E --> P[Action-conditioned prior and sampled transition]
    P --> D[Predicted public features]
    D --> F[Approximate causal feedback at 100 ms]
    F --> P
    P --> R[Three continuation readouts: physical and robust outcomes]
    O[Actual later delivered history] --> Q[Separate query posterior diagnostic]
    Q --> R
    R --> T[Propose immediate stop plus one alternative]
    C[Complete independent CARLA mode branches] --> V[Check all compatible modes for each candidate]
    T --> V
    V --> S[Supported choice or abstention]
```

The upper forecast path never receives the later observations shown in the
separate query path. CARLA branches supply offline supervision and independent
checks; they are not predictor inputs. The scalar baseline bypasses propagation
and has one nominal-support output. Feedback calculations are detached while
gradients flow through the neural transition and recovery readout.
