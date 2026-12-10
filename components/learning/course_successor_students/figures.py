"""Reproducible scientific figures from immutable analysis outputs."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from course_successor_learning.common import ROOT,read,write,sha
from .core_data import BASE,WORLD


def main():
    output=BASE/'figures';output.mkdir(exist_ok=True)
    d=read(WORLD/'CONFIRMATION_ANALYSIS.json')
    arms=['direct','prediction_probe','local_margin','equal_label','local_profile','imagined_profile','full']
    labels=['Direct history','Prediction probe','Local margin','Equal label','Observed profile','Imagined profile','Full profile']
    modes=['actual','no_propagation','recorded_controls','policy_driven']
    colors=['#395e82','#aeb6be','#d69849','#148774']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,ax=plt.subplots(figsize=(12,5.4),layout='constrained')
    for i,mode in enumerate(modes):
        for j,arm in enumerate(arms):
            if mode not in d['tables'][arm]['17']:continue
            values=[d['tables'][arm][str(s)][mode]['successor_only']['macro_group_mae'] for s in [17,29,43]]
            x=j+(i-1.5)*.19
            ax.bar(x,np.mean(values),.18,color=colors[i],label=mode.replace('_',' ') if j==1 else None,alpha=.88)
            ax.scatter(np.asarray([x]*3)+np.asarray([-.035,0,.035]),values,s=14,c='#152431',zorder=3)
    ax.set_xticks(range(len(arms)),labels,rotation=14,ha='right')
    ax.set_ylabel('Clipped normalized margin MAE (lower is better)')
    ax.set_title('Imagined-margin supervision improves successor prediction',loc='left',fontsize=13)
    ax.legend(ncol=4,frameon=False,loc='upper left')
    ax.set_ylim(0,1.35);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
    fig.text(.01,-.035,'Targets clipped to [−2, 2]. 972 assigned successors; 967 resolved; six base groups. Bars: three-seed mean. Dots: individual seeds.',fontsize=9)
    for ext in ['png','svg','pdf']:fig.savefig(output/('stage2_successor_error.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11.5,4.6),layout='constrained',sharey=True)
    horizons=[0.,.5,1.,2.]
    for ax,arm,label in zip(axes,['equal_label','full'],['Equal-label supervision','Full profile objective']):
        for mode,color in zip(modes,colors):
            values=[np.mean([d['tables'][arm][str(seed)][mode]['horizon'][str(h)]['macro_group_mae']
                             for seed in [17,29,43]]) for h in horizons]
            ax.plot(horizons,values,marker='o',color=color,label=mode.replace('_',' '))
        ax.set_title(label,loc='left');ax.set_xlabel('Time after original query (s)')
        ax.set_xticks(horizons);ax.set_ylim(bottom=0);ax.grid(alpha=.18)
    axes[0].set_ylabel('Clipped normalized margin MAE')
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle('Average prediction error depends on the imagined horizon',fontsize=13)
    fig.text(.01,-.04,'Three-seed mean of macro-base-group errors. 162 initial queries; 324 candidates per positive horizon; five unresolved at 2 s.',fontsize=9)
    for ext in ['png','svg','pdf']:fig.savefig(output/('stage2_horizon_error.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.2),layout='constrained')
    for i,arm in enumerate(['equal_label','full']):
        rows=[d['tables'][arm][str(s)]['policy_driven']['successor_only'] for s in [17,29,43]]
        for ax,key,label in zip(axes,['false_admissions','missed_supported'],['False admissions','Missed supported options']):
            values=[r[key] for r in rows]
            ax.scatter([i-.08,i,i+.08],values,s=60,c=['#197f77','#c27532'][i])
            for x,y,seed in zip([i-.08,i,i+.08],values,[17,29,43]):ax.annotate(str(seed),(x,y),xytext=(5,3),textcoords='offset points',fontsize=8)
            ax.set_title(label,loc='left');ax.set_xticks([0,1],['Equal label','Full profile']);ax.set_xlim(-.5,1.5)
            ax.set_ylim(bottom=0);ax.set_ylabel('Count');ax.grid(axis='y',alpha=.18)
    fig.suptitle('Prediction error improvements do not eliminate recovery-boundary mistakes',fontsize=13)
    for ext in ['png','svg','pdf']:fig.savefig(output/('stage2_boundary_errors.'+ext),dpi=180,bbox_inches='tight')
    plt.close(fig)
    inputs={'stage2':sha(WORLD/'CONFIRMATION_ANALYSIS.json')}
    if (BASE/'RESULTS_V2.json').exists():
        result=read(BASE/'RESULTS_V2.json');inputs['students']=sha(BASE/'RESULTS_V2.json')
        fig,axes=plt.subplots(1,3,figsize=(13,4.3),layout='constrained')
        arm_colors={'always_B':'#7b8188','equal_label_causal':'#148774','full_causal':'#c27532',
                    'full_no_propagation':'#766398','reference':'#395e82'}
        arm_labels={'always_B':'Always brake','equal_label_causal':'Equal-label causal','full_causal':'Full causal',
                    'full_no_propagation':'Full without propagation','reference':'Reference-trained student'}
        for ax,phase in zip(axes,['core','pretest','posttest']):
            for arm,t in result['tables'][phase].items():
                r=t['pooled']
                if r['supported_progress_mean_m'] is not None:
                    # A larger open ring keeps equal-label visible where its result
                    # exactly overlaps the no-propagation control.
                    ring=arm=='equal_label_causal'
                    ax.scatter(r['supported_progress_mean_m'],r['supported']/r['completed'],s=125 if ring else 45,label=arm_labels[arm],
                               facecolors='none' if ring else arm_colors[arm],
                               edgecolors=arm_colors[arm] if ring else 'white',linewidths=1.6 if ring else .7)
            ax.set_title({'core':'Single commitment','pretest':'Before correction','posttest':'After correction'}[phase],loc='left');ax.set_xlabel('Progress among supported runs (m)');ax.set_ylim(0,1.05)
            ax.set_xlim(200,505);ax.grid(alpha=.2)
        axes[0].set_ylabel('Qualified supported / assigned');axes[0].legend(fontsize=7,frameon=False,loc='lower left')
        fig.suptitle('Executed support and conditional progress; core and two-decision authority shown separately')
        for ext in ['png','svg','pdf']:fig.savefig(output/('student_support_progress.'+ext),dpi=180,bbox_inches='tight')
        plt.close(fig)
    write(output/'PROVENANCE.json',dict(inputs=inputs,source_sha256=sha(__file__),
        outputs={p.name:sha(p) for p in output.iterdir() if p.suffix in ['.png','.svg','.pdf']},
        note='Seed dots are descriptive repetitions, not independent-scene confidence intervals.'))


if __name__=='__main__':main()
