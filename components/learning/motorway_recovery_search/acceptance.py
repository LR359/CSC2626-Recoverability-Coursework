"""Evidence index; limitations are not converted into passing claims."""
from .common import BASE

ROWS=[
('A01','PASS','Original ZIP and all 30 original file hashes unchanged.','source/final_preservation_check.json'),
('A02','PASS','Source reconstruction and new runs retain separate provenance and IDs.','source/provenance.json; all_runs.csv'),
('A03','PASS','Eleven distinct NPCs retained, including five original left-lane actors.','scenario.json; semantic_checks in outcome.json'),
('A04','PASS','Slow sedan exists while occluded; near-right sedan remains in body checks.','visibility_events.json; initial.json'),
('A05','PASS','Removing braking/slowing or lane intrusion fails semantic mutations.','qualification_audit.json'),
('A06','PASS','Search changes only controller parameters; world generator is frozen separately.','frozen_manifest.json; job.json'),
('A07','LIMITED','Traffic version 10 retains original knots through 10 s but changes tracking and later continuation; not exact v6.','SCENARIO_AND_OBSERVATION_CONTRACT.md'),
('A08','PASS','All contacts and NPC pair proximities retained; pre-ego-impact scene failures distinguished from later consequences.','outcome.json'),
('A09','PASS','Raw world vectors, grade/bank normal and vehicle-aligned road-plane basis recorded.','envelope.py; trace.jsonl'),
('A10','LIMITED','Kinematic caps separate from modeled forces; tire-force/load approximation is not a measured friction certificate.','PHYSICS_QUALIFICATION.md'),
('A11','PASS','Rotation/grade tests plus physical rest, straight, combined and mapped steady-turn records.','qualification_audit.json'),
('A12','LIMITED','Raw API and timestamp-aligned FD retained; both derive from simulator velocities, not independent sensing.','qualification_audit.json; numerical_confirmation_audit.json'),
('A13','PASS','Truncated-circle boundary, combined excess and positive-axis cases tested.','tests/unit/test_mission13.py'),
('A14','PASS','Independent measured evaluator refutes projected/request-compliant cap failures.','runs/media_search_cap_failure/outcome.json'),
('A15','PASS','Requests, projected demands, pedals, steering and actual motion are distinct logged quantities.','trace.jsonl'),
('A16','LIMITED','Measured steering/pedal response qualified; wheel-rate step sensitivity remains, without a universal actuator guarantee.','qualification_audit.json'),
('A17','PASS','All state resets precede scored initialization; scored motion uses physical controls only.','runner.py; execution_versions/'),
('A18','PASS','Actual ego cap exceedance refutes recovery, including contact-free examples.','all_runs.csv; measured_envelope.png'),
('A19','LIMITED','Frozen guard retained; 72 fine-step comparisons expose disagreements rather than prove continuous-time support.','numerical_confirmation_audit.json'),
('A20','PASS','Public packets omit roles, future knots and labels; neural features exclude track identity.','observation.py; proposal.py; qualification_audit.json'),
('A21','PASS','All eleven tracks fit; visible, stale and absent features have separate masks.','proposal.py; qualification_audit.json'),
('A22','PASS','Every other opaque body can occlude centroid/corner rays; stale memory is not refreshed from truth.','observation.py; tests/unit/test_mission13.py'),
('A23','PASS','Full approach, delivered cue and physically executed successor jobs separately named.','configs/mission13/confirmations.json; successor_profile.json'),
('A24','PASS','Pre-decision/post-tick clocks and held applied command verified.','qualification_audit.json; semantic_checks'),
('A25','PASS','Fresh planning runs advance the physical world and record deadline fallback/selected attribution.','live_selection.json; comparison_results.json'),
('A26','LIMITED','Some identical-law prefixes fail frozen matching; their multi-world profile remains UNKNOWN and is excluded from teacher support.','common_history_audit.json; history_qualification/'),
('A27','PASS','NPC mechanisms remain fixed across ego actions; regime is disclosed as scripted/NPC-following, not ego-reactive prediction.','SCENARIO_AND_OBSERVATION_CONTRACT.md'),
('A28','PASS','Actual oriented bodies and conservative independent swept hulls replace a fixed centre gap.','evaluate.py'),
('A29','PASS','Primary and secondary consequences evaluated through the full episode; no-secondary continuation failures retained.','successor_profile.json'),
('A30','PASS','Actual map topology and all background laws extend through 20 s.','configs/mission13/route.json; research_anchor.json'),
('A31','PASS','Every sample of the final three-second interval contributes to support.','terminal_checks in outcome.json'),
('A32','PASS','Complete worlds, timing and common-history gates required; unknown masks and history uncertainty retained.','DEMONSTRATION_ARCHIVE/parents_all.json'),
('A33','PASS','Counterexamples remain controller-scoped; finite search failure is not physical impossibility.','RESEARCH_DECISION.md'),
('A34','LIMITED','Contacts, participant identities and raw pre-impact motion retained; no injury metric or global mitigation optimum claimed.','contacts.json; initial.json; trace.jsonl'),
('A35','PASS','All failed starts and independently executed negative/numerical confirmations retained.','attempts.jsonl; execution_aliases.json'),
('A36','PASS','Six families have separate sampling distributions and mode heads.','search.py; fast_search.py; proposal.py'),
('A37','PASS','Same physical observer, tracker and evaluator for U/P/P+U.','comparison_protocol.json; job.json'),
('A38','PASS','Fixed rejected/uncertain physical audit quota; model scores never become labels.','research_metrics.json'),
('A39','PASS','Measured hard failures cannot be offset by progress or model reward.','evaluate.py; verify_core.py'),
('A40','PASS','Equivalence uses actual controls, trajectories and branches across required worlds.','DEMONSTRATION_ARCHIVE/behavioral_diversity_all.json'),
('A41','PASS','Fixed profile descriptors separate from locally optimized coordinates.','recovery_profiles.csv'),
('A42','PASS','Lineages/worlds/prefixes stay grouped; all fitting targets come from TRAIN.','frozen_manifest.json; learning/training_sources.json'),
('A43','PASS','Verified complete-world, history-qualified TRAIN targets; separate bounded maneuver heads.','learning/training_sources.json; proposal.py'),
('A44','PASS','U/PU 3,072 model rollouts and two physical checks/world; P separately evaluated.','comparison_protocol.json; comparison/'),
('A45','PASS','Three primary seeds after three superseded fits; data-alignment repair only, no aggregation/full-APEX claim.','learning/fits.jsonl; LEARNED_PROPOSAL_RESULTS.md'),
('A46','PASS','Selection, shared projection and fallback have separate recorded attribution.','comparison_results.json; research_metrics.json'),
('A47','PASS','All assigned test instances retained, including invalid and unknown outcomes.','frozen_manifest.json; all_runs.csv'),
('A48','PASS','Reports separate supplied reconstruction, measured E13 evidence and predictions.','SOURCE_AND_CONTRACT_AUDIT.md; RESEARCH_DECISION.md'),
('A49','VERIFY_RELEASE','Core/media manifests identify exact members and external volumes; whole selected parents only.','release_manifest.json; CORE_MANIFEST.json; MEDIA_MANIFEST.json'),
('A50','VERIFY_RELEASE','Selected full episodes recomputed independently; all stored labels reclassified.','portable_verification.json'),
('A51','PASS','All actual attempts accounted below 12,000; six neural fits: three superseded and three primary.','completion_checks.json; attempts.jsonl; learning/fits.jsonl'),
('A52','PASS','Anchor recovery and learned added-value conclusions follow executed results.','RESEARCH_DECISION.md')]

def run(release_verified=False):
 lines=['# Mission 13 — Acceptance evidence','', 'PASS means the stated check is implemented with recorded evidence. LIMITED identifies a material scope restriction, not a hidden pass. Numerical/history failures remain visible; the mission does not claim all requirements became universally true.','', '| Check | Assessment | Finding | Evidence |','|---|---|---|---|']
 for id,status,text,evidence in ROWS:
  if status=='VERIFY_RELEASE':status='PASS' if release_verified else 'PENDING RELEASE VERIFICATION'
  lines.append('| '+ ' | '.join([id,status,text,evidence])+' |')
 (BASE/'ACCEPTANCE_MATRIX.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
 import sys
 run('--release-verified' in sys.argv)
