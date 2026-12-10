#!/usr/bin/env python3
"""Regenerate the report's vector architecture and controlled-study figures.

Run from any directory. Numerical inputs are in ../data; no simulator, model
checkpoint, network request, or training is required.
"""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Ellipse, Rectangle

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'figures'
OUT.mkdir(exist_ok=True)
NAVY = '#20364B'
TEAL = '#087F8C'
SLATE = '#687B8E'
GRAY = '#A8B3BD'
LIGHT = '#ECF1F4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.labelsize':9,
                     'axes.titlesize':10,'xtick.labelsize':8,'ytick.labelsize':8,
                     'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white',
                     'axes.spines.top':False,'axes.spines.right':False})

def save(fig, name):
    fig.savefig(OUT / (name+'.pdf'), bbox_inches='tight', pad_inches=.03)
    fig.savefig(OUT / (name+'.svg'), bbox_inches='tight', pad_inches=.03)
    fig.savefig(OUT / (name+'.png'), dpi=180, bbox_inches='tight', pad_inches=.03)
    plt.close(fig)

def framework():
    fig, ax = plt.subplots(figsize=(7.1,2.65))
    ax.set(xlim=(0,7), ylim=(0,2.6)); ax.axis('off')
    xs=[.05,1.45,2.85,4.25,5.65]; w=1.27
    titles=['CARLA\nscenarios','Policy search\n& reference checks','Recurrent\nworld model','Checked\nexpert teacher','Imitation policy\n& execution']
    subtitles=['Parameters + actors','iCEM / fixed library','Action-conditioned latent','Rank, check, select','Learned choice + feedback']
    for i,x in enumerate(xs):
        ax.add_patch(FancyBboxPatch((x,.91),w,1.34,boxstyle='round,pad=0.018,rounding_size=.05',
                    fc='#F2F8F8' if i==2 else 'white',ec=TEAL if i==2 else SLATE,lw=1.1))
        ax.text(x+.07,2.14,str(i+1),ha='left',va='top',color=TEAL,fontsize=8,fontweight='bold')
        ax.text(x+w/2,1.99,titles[i],ha='center',va='top',fontsize=8.2,fontweight='bold',color=NAVY,linespacing=1.25)
        ax.text(x+w/2,1.02,subtitles[i],ha='center',va='bottom',fontsize=6.8,color=NAVY)
    for i in range(4):
        ax.add_patch(FancyArrowPatch((xs[i]+w+.01,1.55),(xs[i+1]-.02,1.55),arrowstyle='-|>',mutation_scale=9,lw=1,color=SLATE))
    # Scenario icon: road and two vehicles.
    x=xs[0]; ax.plot([x+.23,x+1.04],[1.25,1.25],c=SLATE,lw=.9);ax.plot([x+.23,x+1.04],[1.6,1.6],c=SLATE,lw=.9)
    ax.plot([x+.23,x+1.04],[1.425,1.425],c=GRAY,lw=.7,ls='--')
    ax.add_patch(Rectangle((x+.35,1.31),.22,.11,facecolor=TEAL,edgecolor='none'))
    ax.add_patch(Rectangle((x+.79,1.45),.18,.10,facecolor=NAVY,edgecolor='none'))
    # Constraint icon: maneuver envelope and candidate point.
    x=xs[1]; ax.add_patch(Ellipse((x+.63,1.43),.77,.31,ec=SLATE,fc=LIGHT,lw=.8))
    ax.plot([x+.23,x+1.03],[1.43,1.43],c=GRAY,lw=.6); ax.plot([x+.63,x+.63],[1.22,1.64],c=GRAY,lw=.6)
    ax.scatter([x+.79],[1.47],c=TEAL,s=15,zorder=3)
    # Latent model icon.
    x=xs[2]
    for u in [.3,.64,.98]: ax.add_patch(Circle((x+u,1.44),.09,ec=TEAL,fc='white',lw=1))
    for a,b in [(.39,.55),(.73,.89)]:ax.annotate('',(x+b,1.44),(x+a,1.44),arrowprops={'arrowstyle':'->','color':TEAL,'lw':.8})
    ax.text(x+.64,1.23,'recovery profile',ha='center',fontsize=6.8,color=TEAL)
    # Teacher icon: evaluated shortlist.
    x=xs[3]
    for j in range(3):
        yy=1.6-.15*j
        ax.plot([x+.3,x+.87],[yy,yy],color=GRAY,lw=2)
        ax.scatter([x+.99],[yy],s=13,c=TEAL if j!=1 else GRAY)
    # High-level policy to controller icon.
    x=xs[4]; ax.add_patch(FancyBboxPatch((x+.21,1.33),.28,.24,boxstyle='round,pad=.01',ec=TEAL,fc='white',lw=.8))
    ax.text(x+.35,1.45,'policy',ha='center',va='center',fontsize=6,color=TEAL)
    ax.annotate('',(x+.74,1.45),(x+.51,1.45),arrowprops={'arrowstyle':'->','color':SLATE,'lw':.8})
    ax.add_patch(Circle((x+.91,1.45),.17,ec=NAVY,fc='white',lw=1))
    for dx,dy in [(0,.14),(-.12,-.08),(.12,-.08)]: ax.plot([x+.91,x+.91+dx],[1.45,1.45+dy],c=NAVY,lw=.7)
    # Explicit independent-check connection.
    p2=xs[1]+w/2; p4=xs[3]+w/2
    ax.plot([p2,p2,p4,p4],[.9,.60,.60,.85],color=TEAL,lw=1)
    ax.annotate('',(p4,.91),(p4,.78),arrowprops={'arrowstyle':'-|>','color':TEAL,'lw':1})
    ax.text((p2+p4)/2,.64,'independently evaluated candidate outcomes',ha='center',va='bottom',fontsize=7.4,color=TEAL,
            bbox={'facecolor':'white','edgecolor':'none','pad':1.0})
    # Labels on the main learned-data route.
    ax.text(3.49,2.40,'Qualified profiles  /  predicted rankings  /  checked demonstrations',ha='center',fontsize=8,color=NAVY)
    ax.text(3.5,.23,'Broad construction: diverse feedback families    |    Controlled evaluation: matched finite libraries',
            ha='center',fontsize=7.2,color=SLATE)
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    save(fig,'framework')

def predictions():
    m=json.loads((ROOT/'data/motorway_predictions.json').read_text())
    p=json.loads((ROOT/'data/pedestrian_predictions.json').read_text())
    panels=[('Motorway', [('Direct history','direct_conditioned'),('Motion + clock','trained_cv_clock'),('Causal dynamics','equal_label_causal'),('+ profile objective','full_profile_causal')],m['models']),
            ('Pedestrian',[('Direct history','direct'),('Finite mode','finite_mode'),('Deterministic','deterministic'),('Stochastic','stochastic'),('+ profile objective','full')],p['arms'])]
    fig,axs=plt.subplots(1,2,figsize=(7.05,2.7),gridspec_kw={'width_ratios':[1,1]})
    for i,(title,rows,data) in enumerate(panels):
        ax=axs[i]
        for j,(lab,key) in enumerate(rows):
            d=data[key]; values=np.array(d['seed_mae'] if 'seed_mae' in d else list(d['mae_by_seed'].values()))
            col=TEAL if key in ['equal_label_causal','stochastic','full','full_profile_causal'] else SLATE
            mean=float(values.mean());sd=float(values.std(ddof=1))
            yy=len(rows)-1-j
            ax.plot([0,mean],[yy,yy],color=LIGHT,lw=8,zorder=1)
            ax.errorbar(mean,yy,xerr=sd,fmt='D',color=col,ms=4.4,capsize=3,lw=1.1,zorder=4)
            for v,off in zip(values,[-.10,0,.10]):ax.plot(v,yy+off,'o',color=col,ms=3.1,alpha=.65,zorder=3)
            ax.text(.283,yy,f'{mean:.4f}',va='center',ha='right',fontsize=8,color=NAVY)
        ax.set_yticks(range(len(rows)),[x[0] for x in rows[::-1]])
        ax.set_xlim(0,.292);ax.set_ylim(-.5,len(rows)-.2)
        ax.set_xticks([0,.1,.2]);ax.grid(axis='x',color=LIGHT,lw=.8)
        ax.set_xlabel('Recovery-margin MAE')
        ax.set_title(f'({chr(97+i)}) {title}',loc='left',fontweight='bold',color=NAVY,pad=10)
        ax.tick_params(axis='y',length=0);ax.spines['left'].set_visible(False)
    fig.subplots_adjust(left=.19,right=.995,bottom=.23,top=.86,wspace=.78)
    save(fig,'prediction_comparison')

def structured():
    fig=plt.figure(figsize=(3.45,3.05))
    ax=fig.add_axes([.08,.69,.86,.27]);ax.set(xlim=(6.00,7.15),ylim=(-.15,1.1));ax.axis('off')
    ax.add_patch(Rectangle((6.14,.30),.66,.15,fc=LIGHT,ec='none'))
    ax.plot([6.14,6.8],[.375,.375],color=SLATE,lw=1.6)
    ax.plot([6.8,7.14],[.375,.61],color=TEAL,lw=1.2)
    ax.plot([6.8,7.14],[.375,.20],color=NAVY,lw=1.2)
    for x in [6.14,6.22,6.8]:ax.plot([x,x],[.26,.48],c=SLATE,lw=.8)
    ax.scatter([6.22],[.375],c=TEAL,s=18,zorder=3)
    ax.text(6.14,.19,'Decision\n6.14 s',ha='center',va='top',fontsize=7)
    ax.annotate('Shared minimum\n6.22 s',(6.22,.48),(6.36,1.02),ha='center',va='top',fontsize=7,
                 arrowprops={'arrowstyle':'-','color':GRAY,'lw':.6})
    ax.text(6.8,.09,'New command\n6.80 s',ha='center',va='top',fontsize=7)
    ax=fig.add_axes([.39,.14,.59,.45])
    labels=['Original scalar','Continuation\nscalar','Original\ncomponents','Continuation +\nterminal components']
    vals=[0,333,391,391]
    for j,(lab,v) in enumerate(zip(labels,vals)):
        yy=3-j; col=TEAL if j>=2 else SLATE
        ax.barh(yy,v,color=col,height=.48,zorder=2)
        ax.text(v+8,yy,f'{v}/391',va='center',fontsize=7.4,color=NAVY)
    ax.set_yticks(range(4),labels[::-1]);ax.tick_params(axis='y',length=0,labelsize=7.3)
    ax.set_xlim(0,495);ax.set_xticks([0,200,400]);ax.tick_params(axis='x',labelsize=7)
    ax.set_xlabel('Pairs distinguished',fontsize=8);ax.spines['left'].set_visible(False)
    ax.grid(axis='x',color=LIGHT,lw=.6,zorder=0)
    save(fig,'structured_targets')

def seed_table():
    m=json.loads((ROOT/'data/motorway_predictions.json').read_text())
    p=json.loads((ROOT/'data/pedestrian_predictions.json').read_text())
    lines=[]
    for label,key in [('Direct','direct_conditioned'),('Motion + clock','trained_cv_clock'),('Causal','equal_label_causal'),('Full profile','full_profile_causal')]:
        vals=m['models'][key]['seed_mae'];lines.append('Motorway / '+label+' & '+' & '.join(f'{v:.5f}' for v in vals+[np.mean(vals)])+r' \\')
    lines.append(r'\midrule')
    for label,key in [('Direct','direct'),('Finite mode','finite_mode'),('Deterministic','deterministic'),('Stochastic','stochastic'),('Full profile','full')]:
        vals=list(p['arms'][key]['mae_by_seed'].values());lines.append('Pedestrian / '+label+' & '+' & '.join(f'{v:.5f}' for v in vals+[np.mean(vals)])+r' \\')
    table_header = (r'\begin{tabular}{@{}lrrrr@{}}'+'\n'+r'\toprule'+'\n'+
                    r'Study / model & Seed 17 & Seed 29 & Seed 43 & Mean\\'+'\n'+r'\midrule'+'\n')
    (ROOT/'data'/'seed_table.tex').write_text(table_header+'\n'.join(lines)+'\n'+r'\bottomrule'+'\n'+r'\end{tabular}'+'\n')

if __name__=='__main__':
    framework();predictions();structured();seed_table()
    print('Generated framework, prediction comparison, structured-target figure, and seed table.')
