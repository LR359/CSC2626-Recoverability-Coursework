"""Static scientific figures from the complete pilot, never illustrative physics."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from .common import BASE,read


def main():
    r=read(BASE/'RESULTS.json');fig,axes=plt.subplots(2,1,figsize=(12,8),gridspec_kw={'height_ratios':[1,2]})
    fig.suptitle('Post-action replanning: timing qualification',fontsize=19,fontweight='bold',x=.08,ha='left')
    ax=axes[0]
    for y,plan in enumerate(['cue/BR','BR/h0.5/R_d16']):
        row=next(x for x in r['records'] if x['plan']==plan and x['condition']=='post_action')
        t=row['timing'];first=t['first_application_s']-t['query_s'];decision=t['decision_after_cue_s']
        ax.barh(y,first,height=.35,color='#cbd5e1',label='Output held' if y==0 else None)
        ax.barh(y,decision-first,left=first,height=.35,color='#16837a',label='Applied feedback' if y==0 else None)
        ax.scatter([1.],[y],marker='|',s=450,color='#b45309',linewidth=3,label='Old decision' if y==0 else None,zorder=4)
        ax.scatter([decision],[y],marker='|',s=450,color='#172554',linewidth=3,label='New decision' if y==0 else None,zorder=4)
        ax.text(decision+.04,y,'%.2f s'%decision,va='center',fontsize=10)
    ax.set(yticks=[0,1],yticklabels=['Unswitched BR','BR → R at 0.5 s'],xlim=(0,1.95),xlabel='Seconds after the conflict cue')
    ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,1.35),ncol=4,frameon=False)
    ax.spines[['top','right']].set_visible(False)
    ax=axes[1];labels=[];s=[];f=[];u=[]
    for row in r['records']:
        labels.append(row['context'].replace('s2pt','TRAIN ')+' · '+('BR' if row['plan']=='cue/BR' else 'BR→R')+' · '+row['condition'].replace('_',' '))
        s.append(row['counts'].get('SUPPORTED',0));f.append(row['counts'].get('REFUTED',0));u.append(row['counts'].get('UNRESOLVED',0))
    y=np.arange(len(labels));ax.barh(y,s,color='#16837a',label='Supported');ax.barh(y,f,left=s,color='#c05640',label='Refuted')
    ax.barh(y,u,left=np.array(s)+f,color='#94a3b8',label='Unresolved / ineligible')
    ax.set(yticks=y,yticklabels=labels,xticks=range(7),xlim=(0,6),xlabel='Independently checked continuation actions (six per state)')
    ax.tick_params(axis='y',labelsize=9);ax.invert_yaxis();ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='lower right',frameon=False,bbox_to_anchor=(1.,1.01),ncol=3)
    fig.text(.08,.025,'TRAIN-only: 2 independent parameter groups; fixed plans; unchanged safety limits. No trained-policy benefit claimed.',fontsize=10,color='#475569')
    fig.subplots_adjust(left=.34,right=.95,top=.85,bottom=.1,hspace=.65)
    for suffix in ['png','svg']:fig.savefig(BASE/('SUMMARY_FIGURE.'+suffix),dpi=170,facecolor='white')
    svg=BASE/'SUMMARY_FIGURE.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')

if __name__=='__main__':main()
