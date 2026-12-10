"""Publication-exportable complete-lineage results, with honest uncertainty."""
import json
import numpy as np
from .common import BASE

def run():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 r=json.loads((BASE/'comparison_results.json').read_text());m=json.loads((BASE/'research_metrics.json').read_text());p=BASE/'figures';p.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);colors=['#356c97','#d49b3c','#428672']
 for ax,metric,title in zip(axes,['offline_any_supported','fresh_live_supported'],['Offline · input-history-qualified support','Fresh execution · 0.20 s deadline']):
  for i,arm in enumerate(['U','P','PU']):
   x=r['metrics'][arm][metric];ax.bar(i,x['mean'],color=colors[i],width=.6);ax.errorbar(i,x['mean'],yerr=np.array([[x['mean']-x['ci95'][0]],[x['ci95'][1]-x['mean']]]),color='#14252f',capsize=5)
  ax.set(xticks=[0,1,2],xticklabels=['U','P','P+U'],ylim=(0,1.05),ylabel='Supported lineage fraction',title=title);ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 for family,label,color in [('B','Fixed strongest braking','#5e4a6e'),('F','Fixed adaptive following','#8b5c33')]:
  axes[0].axhline(r['fixed_baselines'][family]['qualified_supported']['mean'],color=color,ls='--',lw=1.5,label=label)
 axes[0].legend(fontsize=8,loc='lower left')
 axes[1].set_xticklabels(['U\n(fallback B)','P\n(selected)','P+U\n(fallback B)'])
 fig.suptitle('Three seeds · independent-lineage bootstrap · unknown is not demonstrated support');fig.savefig(p/'matched_comparison.png',dpi=200);fig.savefig(p/'matched_comparison.pdf');plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(11,4),constrained_layout=True);curve=m['cost_curve'];axes[0].step([x['calls_per_world'] for x in curve],[x['supported_lineages']/x['assigned_lineages'] for x in curve],where='post',color=colors[0],marker='o');axes[0].set(xlabel='Executed shortlist ranks per required world',ylabel='Fraction with a supported witness',ylim=(0,1),title='Teacher shortlist · 8 checked candidates')
 for i,arm in enumerate(['U','P','PU']):
  x=r['metrics'][arm];axes[1].bar(i,x['selected_worlds'],color='#d49b3c',label='Selected controller' if i==0 else None);axes[1].bar(i,x['fallback_worlds'],bottom=x['selected_worlds'],color='#aeb9bf',label='Deadline fallback' if i==0 else None)
 axes[1].set(xticks=[0,1,2],xticklabels=['U','P','P+U'],ylabel='World executions',title='Who actually controlled the fresh run?');axes[1].legend()
 for ax in axes:ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
 fig.savefig(p/'cost_and_attribution.png',dpi=200);fig.savefig(p/'cost_and_attribution.pdf');plt.close(fig)
 print('RESULT_FIGURES',flush=True)

if __name__=='__main__':run()
