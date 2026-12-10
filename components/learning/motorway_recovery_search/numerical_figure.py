"""Expose traffic acceleration sensitivity without clipping raw peaks."""
import json
import numpy as np
from .common import BASE,G

def run():
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 a=json.loads((BASE/'numerical_confirmation_audit.json').read_text());x=[];y=[];bad=[]
 for r in a['pairs']:
  values=[]
  for tag in [r['nominal'],r['fine']]:
   o=json.loads((BASE/'runs'/tag/'outcome.json').read_text());values.append(max(v['max_ax'] for name,v in o['envelope'].items() if name!='ego')/G)
  x.append(values[0]);y.append(values[1]);bad.append(not r['same_status'])
 fig,axes=plt.subplots(1,2,figsize=(11,4.3),constrained_layout=True);ax=axes[0];x=np.array(x);y=np.array(y);bad=np.array(bad);ax.scatter(x[~bad],y[~bad],color='#39734d',label='Same classification',alpha=.7);ax.scatter(x[bad],y[bad],marker='x',s=50,color='#c23b40',label='Traffic envelope invalid at 10 ms');ax.axhline(.5,color='#c23b40',ls='--',lw=1);ax.axvline(.5,color='#c23b40',ls='--',lw=1);ax.set(xlabel='Maximum NPC propulsion at 20 ms / g',ylabel='Maximum NPC propulsion at 10 ms / g',title='72 pairs · raw NPC peaks include impact consequences');ax.legend(fontsize=8);ax.grid(alpha=.2)
 tags=['B','F','BR'];coarse=['media_anchor_B','media_search_follow','media_search_staged_right'];xx=np.arange(3)
 for offset,ids,label,color in [(-.18,coarse,'20 ms','#3c7198'),(.18,['final_anchor_fine_'+f for f in tags],'10 ms','#519474')]:
  margins=[json.loads((BASE/'runs'/tag/'outcome.json').read_text())['margins']['envelope'] for tag in ids];axes[1].bar(xx+offset,margins,width=.36,label=label,color=color)
 axes[1].axhline(.15,ls=':',color='#7c858c',label='Nominal uncertainty guard');axes[1].set(xticks=xx,xticklabels=['Strong braking','Following','Optimized BR'],ylabel='Minimum measured ego envelope margin (m/s²)',title='Final anchor witnesses pass both tested steps');axes[1].legend(fontsize=8);axes[1].grid(axis='y',alpha=.2);axes[1].set_axisbelow(True)
 p=BASE/'figures';fig.savefig(p/'numerical_sensitivity.png',dpi=200);fig.savefig(p/'numerical_sensitivity.pdf');plt.close(fig)

if __name__=='__main__':run()
