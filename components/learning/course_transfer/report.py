"""Human-readable experimental attribution, scientific figures and offline review."""
import collections,html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .common import *
from .evaluate import metrics

ARMS=['family_median','descriptor_ridge','direct_history','equal_label','full']
LABELS=['Family median','Descriptor ridge','Direct history','Equal-label WM','Full WM']
def arm(name):return name.rsplit('_seed',1)[0]
def mean(values):return float(np.mean(values)) if values else None

def main():
 stages=[s for s in ['development','confirmation'] if (BASE/(s+'_PREDICTIONS.json')).exists()]
 summaries={};tables=[]
 for stage in stages:
  d=read(BASE/(stage+'_PREDICTIONS.json'));summary=[]
  for method in ARMS:
   for subset in ['familiar','withheld']:
    rows=[r for r in d['summary'] if arm(r['model'])==method and r['subset']==subset]
    delta=[r for r in d['parameter_deltas'] if arm(r['model'])==method and r['scored']]
    summary.append(dict(arm=method,subset=subset,mean_macro_group_mae=mean([r['macro_group_mae'] for r in rows if r['macro_group_mae'] is not None]),false_admissions_by_seed=[r['false_admissions'] for r in rows],retained_by_seed=[r['retained_supported'] for r in rows],supported=rows[0]['supported'],resolved=rows[0]['resolved_scored'],unknown_admissions_by_seed=[r['admitted_unresolved'] for r in rows],unknown_contact_admissions_by_seed=[r['admitted_unresolved_with_contact'] for r in rows],mean_parameter_delta_error=mean([r['absolute_delta_error'] for r in delta])))
  summaries[stage]=summary
  data=read(BASE/(stage+'_data.json'))['records'];counts=collections.Counter(r['status'] for r in data)
  tables.append(f'## {stage.capitalize()}\n\n{len(data)} physical executions: '+', '.join(f'{n} {k.lower()}' for k,n in sorted(counts.items()))+f". {sum(r['scored'] for r in data)} labels pass both physical and history qualification.\n\n| Predictor | Familiar MAE | Withheld MAE | Withheld false admissions by seed | Withheld supported retained by seed |\n|---|---:|---:|---|---|")
  for method,label in zip(ARMS,LABELS):
   a=next(r for r in summary if r['arm']==method and r['subset']=='familiar');b=next(r for r in summary if r['arm']==method and r['subset']=='withheld')
   tables.append(f"| {label} | {a['mean_macro_group_mae']:.4f} | {b['mean_macro_group_mae']:.4f} | {b['false_admissions_by_seed']} | {b['retained_by_seed']} / {b['supported']} |")
  tables.append('\nNeural means average three optimization seeds on the same physical panel. Counts are per seed, not pooled independent trials. Delta errors and every component margin remain in the machine-readable results.\n')
  tables.append('\n| Predictor | Error in predicted parameter-induced margin change |\n|---|---:|')
  for method,label in zip(ARMS,LABELS):
   row=next(r for r in summary if r['arm']==method and r['subset']=='withheld')
   tables.append(f"| {label} | {row['mean_parameter_delta_error']:.4f} |")
  md=read(BASE/(stage+'_data.json'));lookup={r['tag']:r for r in md['records']};pairs=[p for p in md['pairs'] if p['scored']]
  changed=sum((lookup[p['base']]['margin']>=0)!=(lookup[p['changed']]['margin']>=0) for p in pairs)
  saturated=sum(abs(lookup[p['base']]['raw_margin'])>=2 and abs(lookup[p['changed']]['raw_margin'])>=2 for p in pairs)
  tables.append(f'\nParameter interventions change binary support in {changed}/{len(pairs)} qualified pairs. Both raw margins are clipped in {saturated}/{len(pairs)} pairs. A zero-delta predictor can be strong when most profiles barely change or failures saturate. Absolute MAE alone does not show that a model learned the effect of the new parameter.\n')
 uncertainty={}
 if 'confirmation' in stages:
  d=read(BASE/'confirmation_PREDICTIONS.json');rows=[r for r in d['predictions'] if r['scored'] and r['novel']];groups=sorted({r['group'] for r in rows});by={}
  for method in ['equal_label','full']:
   by[method]=[mean([abs(r['prediction']-r['margin']) for r in rows if arm(r['model'])==method and r['group']==g]) for g in groups]
  delta=np.array(by['full'])-by['equal_label'];rng=np.random.default_rng(1729);boot=delta[rng.integers(0,len(delta),size=(10000,len(delta)))].mean(1)
  uncertainty=dict(groups=groups,full_minus_equal_by_group=delta.tolist(),mean_difference=float(delta.mean()),descriptive_cluster_bootstrap_95_percentile=np.quantile(boot,[.025,.975]).tolist(),replicates=10000,scope='Resample four scenario groups, keeping siblings/seeds together. Descriptive interval only; four groups cannot support broad statistical generalization. No physical repeated-execution variance estimated.')
  tables.append(f"## Group uncertainty\n\nFull minus equal-label withheld-margin MAE: {delta.mean():.4f}; four-group bootstrap interval {np.quantile(boot,.025):.4f} to {np.quantile(boot,.975):.4f}. Negative favors full. This is a descriptive interval from only four parameter groups; it is not broad evidence of significance.\n")
  sensitivity=[]
  for method in ARMS:
   rs=[r for r in d['predictions'] if arm(r['model'])==method and r['novel'] and r['group']!='tf00']
   sensitivity.append(dict(arm=method,**metrics(rs)))
  uncertainty['post_freeze_sensitivity_excluding_tf00']=sensitivity
  tables.append('The provenance audit found that tf00 shares speed and effective braking onset with historical selector group s00 despite a nominal 0.005 s phase difference. It was not in world-model training, but is not a wholly new effective scene. All assigned outcomes remain in the primary analysis. The explicitly post-freeze sensitivity below excludes tf00; the other three groups have new speed settings.\n\n| Predictor | Withheld MAE excluding historical overlap |\n|---|---:|')
  for row in sensitivity:tables.append(f"| {row['arm']} | {row['macro_group_mae']:.4f} |")
  tables.append('\nSensitivity counts in SUMMARY.json combine fit seeds only for bookkeeping; they are not additional physical trials.\n')
 imag=read(BASE/'IMAGINATION.json');im=[]
 tables.append('## Short imagination diagnostics\n\nIndependent references retain the full original horizon and prefix violations. Each horizon has four development prefix/continuation executions, not fresh confirmation scenes.\n\n| Predictor / protocol | 0.5 s MAE | 1 s MAE | 2 s MAE |\n|---|---:|---:|---:|')
 for method in ['equal_label','full']:
  for protocol in ['no_propagation','recorded_controls','policy_driven_approximate','measured_successor']:
   vals=[]
   for h in [.5,1.,2.]:
    rs=[r for r in imag['summary'] if arm(r['model'])==method and r['protocol']==protocol and r['horizon_s']==h]
    vals.append(mean([r['macro_group_mae'] for r in rs]));im.append(dict(arm=method,protocol=protocol,horizon_s=h,mae=vals[-1]))
   tables.append('| '+method+' / '+protocol+' | '+' | '.join(f'{x:.4f}' for x in vals)+' |')
 causal=[r for r in imag['results'] if r['protocol']=='policy_driven_approximate'];unknown=sum(bool(r['unknown_size_tracks']) for r in causal)
 tables.append(f'\n**Interface limits:** {unknown}/{len(causal)} model/prefix/horizon rollouts introduce tracks without query-known dimensions. Those predictions use the declared generic geometry and remain approximate. Maximum control difference when reconstructing measured compact feedback is {max(r["measured_compact_reconstruction_control_error"] for r in imag["compact_feedback_reconstruction"]):.6f}. Exact full-observation request and tracker replay is a different test.\n')
 tables.append('The 0.5-second forecast lies inside the 0.65-second command delay; its controls largely retain the entry hold. The original successor training used a BR prefix at one second. Other prefix policies and horizons add successor-distribution shift. Poor successor scoring cannot be attributed uniquely to dynamics or the pair loss.\n')
 known=[r for r in imag['results'] if r['policy']=='BR' and abs(r['horizon_s']-1.)<1e-6]
 write(BASE/'SUCCESSOR_TRAINING_SUPPORT.json',dict(trained_prefix_family='BR',trained_parameters=read(ROOT/'configs/course_comparison/frozen_v1.json')['prefix_policy']['parameters'],trained_successor_horizon_s=1.,known_prefix_time_diagnostic=known,scope='Only one development context at the trained prefix/time; all remaining cells change prefix parameters/family and/or successor time.'))
 tables.append('## Interpretation and limits\n\nAll parameter interventions changed real requested and applied behavior. Within-family training support was nevertheless a single value. This is a frozen-model extrapolation challenge, not a parameter-interpolation or new-composition result.\n\nThe reference envelope and terminal criteria were unchanged. In this panel, large post-contact envelope failures can dominate raw margins; clipped values may hide differences between failed executions. Always inspect parameter deltas, component margins and support decisions together.\n\nThe policy-driven loop is causal but uses an explicitly approximate geometry decoder and intermediate feedback. Passing request/queue replay does not make that decoder exact, establish vehicle-dynamics accuracy, or prove that all hidden worlds are covered.\n\nLoss diagnostics use frozen-checkpoint TRAIN gradient snapshots and historical scalar curves. Large/conflicting gradients suggest hypotheses; they are not a controlled causal explanation. No objective or model weights were changed.\n\nA preserved numerical attempt exceeded the original CPU replay tolerance. Disabling cuDNN TF32 for inference is documented in NUMERICAL_AMENDMENT.json; the original results remain archived. No physical outcome, acceptance rule or parameter was replaced. A separate preserved sampling amendment removes other evaluation endpoints from each horizon-specific recurrent history; the original 10Hz-plus-query sampling is restored without changing any applied-action interval.\n')
 write(BASE/'SUMMARY.json',dict(stages=summaries,uncertainty=uncertainty,imagination=im,unknown_geometry_rollouts=unknown,causal_rollouts=len(causal)))
 (BASE/'RESULTS.md').write_text('# Frozen motorway parameter transfer\n\n'+'\n'.join(tables))
 stage=stages[-1];fig,axs=plt.subplots(1,2,figsize=(12,4.5),layout='constrained')
 for i,subset in enumerate(['familiar','withheld']):
  vals=[next(r['mean_macro_group_mae'] for r in summaries[stage] if r['arm']==m and r['subset']==subset) for m in ARMS]
  axs[i].bar(LABELS,vals,color=['#95a5a6','#64748b','#3282b8','#16856b','#b66938'])
  raw=read(BASE/(stage+'_PREDICTIONS.json'))['summary']
  for j,method in enumerate(ARMS):
   seed_values=[r['macro_group_mae'] for r in raw if arm(r['model'])==method and r['subset']==subset]
   if len(seed_values)>1:axs[i].scatter(np.linspace(j-.10,j+.10,len(seed_values)),seed_values,c='black',s=22,zorder=5)
  axs[i].set_title(stage.capitalize()+': '+subset+' policies');axs[i].set_ylabel('Clipped margin MAE (lower is better)');axs[i].tick_params(axis='x',labelrotation=22);axs[i].grid(axis='y',alpha=.2)
 fig.suptitle('Dots show training seeds on the same scene groups',fontsize=10)
 fig.savefig(BASE/'transfer_comparison.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(11,4),layout='constrained')
 for ax,method in zip(axs,['equal_label','full']):
  for protocol in ['no_propagation','recorded_controls','policy_driven_approximate','measured_successor']:
   vals=[r['mae'] for r in im if r['arm']==method and r['protocol']==protocol];ax.plot([.5,1,2],vals,'o-',label=protocol.replace('_',' '))
  ax.set_title(method.replace('_',' '));ax.set_xlabel('Prediction horizon (s)');ax.set_ylabel('Full-horizon continuation margin MAE');ax.grid(alpha=.2)
 axs[1].legend(fontsize=8);fig.savefig(BASE/'imagination_comparison.png',dpi=160);plt.close(fig)
 text=(BASE/'RESULTS.md').read_text()
 (BASE/'index.html').write_text('<!doctype html><html><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Motorway policy transfer</title><style>body{max-width:1100px;margin:40px auto;padding:0 20px;font:17px/1.6 system-ui;color:#182937;background:#f8fafc}img{width:100%;background:white;border-radius:12px}pre{white-space:pre-wrap;font:14px/1.6 ui-monospace}a{color:#126b78}</style><h1>Motorway policy transfer</h1><p>Frozen policy parameters, independent CARLA outcomes and causal imagination diagnostics.</p><p><a href="INTERPRETATION.md">Read the interpretation</a> · <a href="RESULTS.md">Full results</a> · <a href="SUMMARY.json">Numerical summary</a></p><img src="transfer_comparison.png" alt="Transfer error comparison"><img src="imagination_comparison.png" alt="Short imagination comparison"><pre>'+html.escape(text)+'</pre></html>')
 print('Report',stages)
if __name__=='__main__':main()
