# Mission 17 architecture and information contract

The system answers two different questions: forecast the recovery options that will remain after a prescribed response, then teach a policy to select a continuation once later observations arrive. Both use structured observations; this is not an image-based driving network.

```mermaid
flowchart TD
  Q[Public history available at the original cue] --> E[TRAIN normalization and 64-unit recurrent encoder]
  P[Known initial plan and prediction horizon] --> F
  E --> F[Direct prediction, trained CV propagation, or causal residual dynamics]
  C[Causal controller: actions generated from predicted feedback] --> F
  F --> R[Six continuation margins and progress estimates]
  R --> T[Propose two non-B actions and mandatory B]
  T --> V[Three independent full-horizon reference checks]
  V --> L[Most progressive supported teaching target, or no positive target]
  L --> S[Train a separate continuation student on TRAIN histories]
  O[Actual public observations delivered by the later decision] --> S
  S --> A[Raw argmax, or three-check filtered choice]
  A --> X[Fresh complete CARLA execution and full reference evaluation]
```

The later observations do not feed the original-cue forecast. Reference outcomes are supervision/checking information, not policy input features. All confirmation cue forecasts and later student probability vectors are saved before the associated continuation suffix executes.

## Forecasting model

Each observation has 99 structured features. TRAIN-only means and scales normalize the encoder input; binary known/visible fields are unchanged. The recurrent encoder combines these features with a 30-value action-interval representation, projects to 64 dimensions with a tanh layer, and updates a 64-unit GRU. Its state retains an explicit copy of the 99 physical observation features in their original feature units for propagation.

The causal model updates its 64-dimensional hidden state through a residual dynamics MLP (128 hidden units). A linear decoder produces an observation correction on top of a constant-velocity and known-clock/action baseline. Known time/action fields are preserved, object ages are nonnegative and visibility/known values are bounded. The synthetic observation is re-encoded recurrently. Controller calculations are detached from differentiation; gradients still pass through neural transitions. Actual future controls or observations are not supplied to these causal rollouts.

For each of six continuation descriptors, separate 96-unit SiLU readouts predict the clipped recovery margin and progress/500. Their input is the 64-dimensional hidden state, eight continuation-descriptor features, two known-plan indicators and horizon/2.

The direct arm reads the original-cue encoded state. The CV arm uses its own trained encoder/readouts on simple propagated observations and does not use a learned residual transition. The equal-label and full arms use learned residual dynamics; full adds the observed/imagined recovery-profile distance objectives through a 16-dimensional projection. No-terminal changes only the registered margin target, which happens to change zero labels in this dataset.

These are deterministic recurrent models. There is no stochastic latent prior/posterior or calibrated belief distribution. Training seeds are repeated fits, not latent uncertainty samples.

## Training comparison and attribution limits

All arms use the same qualified outcome labels, permitted query-time information, three seeds, 600 updates, batch size 24 and Adam at 0.002. Direct and CV optimize forecast margin plus forecast progress losses. The causal arms also receive the registered observed-margin and dynamics objectives: actual margin weight 1, imagined margin 0.3, single/multistep prediction weights 1, common forecast-progress weight 1 and variance weight 0.01. Full adds observed/imagined profile losses at 0.1 each.

Thus the primary result compares complete registered learning systems. Their total training objectives are not identical, so a small causal-versus-CV improvement cannot be attributed exclusively to the residual transition in isolation. Full versus equal-label is the more direct test of the added profile objectives. Training parameters and compute are reported separately rather than claiming equal trainable parameter counts.

## Continuation student and physical authority

A separate student receives 103 features: the 99 public observation features, cue activation, two known-plan indicators and elapsed cue time/2. It uses a 64-unit tanh encoder, a 64-unit GRU and a six-action categorical head, with common TRAIN normalization and 600 full-batch cross-entropy updates. Every teacher uses this same student architecture. Exported NumPy inference is checked against PyTorch probabilities and argmax decisions.

The experiment prescribes the initial response. The student chooses one later continuation after the required uninterrupted applied-control interval. It does not choose the initial plan or repeatedly replan forever. The original low-level controller, command queue, delay, hold, physical envelope and full 28-second reference horizon remain in force.

Raw execution uses the student's argmax. Checked execution verifies its two highest-probability non-B options plus B, then chooses the most progressive supported checked action. Cached checks are usable only after exact reached-prefix matching. This is a simulation verification benchmark with three charged checks, not an on-road real-time safety oracle.
