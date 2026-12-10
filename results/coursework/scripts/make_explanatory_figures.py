#!/usr/bin/env python3
"""Regenerate explanatory vector figures; all data are packaged, no simulation.
The framework is conceptual. The target timeline encodes event times, not
measured path magnitudes. Adapted from report B's supplied plotting source.
"""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle, Circle, Ellipse
R=Path(__file__).resolve().parents[1];OUT=R/'figures'
NAVY='#20364B';TEAL='#087F8C';SLATE='#687B8E';LIGHT='#ECF1F4'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'pdf.fonttype':42,'ps.fonttype':42,'savefig.facecolor':'white'})
def save(fig,name):
 for ext in ['pdf','png','svg']:fig.savefig(OUT/(name+'.'+ext),bbox_inches='tight',pad_inches=.04,dpi=180)
 plt.close(fig)
def framework():
 fig,ax=plt.subplots(figsize=(7.15,2.8));ax.set(xlim=(0,10),ylim=(0,3.9));ax.axis('off')
 def card(x,y,w,h,title,sub,color=SLATE):
  ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.015,rounding_size=.07',fc='#F2F8F8' if color==TEAL else 'white',ec=color,lw=1))
  ax.text(x+w/2,y+h-.12,title,ha='center',va='top',fontsize=8,fontweight='bold',color=NAVY)
  ax.text(x+w/2,y+.12,sub,ha='center',va='bottom',fontsize=6.8,color=NAVY,linespacing=1.25)
 def arrow(x,y,xx,yy,c=SLATE):
  ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=10,lw=1,color=c))
 card(.05,1.4,1.75,1.65,'Construct & search','Scenes + actors\nCausal policy families')
 # Recognizable road icon.
 for yy in [2.12,2.52]:ax.plot([.33,1.52],[yy,yy],color=SLATE,lw=.8)
 ax.plot([.33,1.52],[2.32,2.32],color=SLATE,lw=.7,ls='--')
 ax.add_patch(Rectangle((.45,2.17),.3,.12,fc=TEAL));ax.add_patch(Rectangle((1.12,2.35),.27,.12,fc=NAVY))
 card(2.10,1.4,1.7,1.65,'Execute & label','CARLA checks\nRecovery profiles')
 ax.add_patch(Ellipse((2.95,2.3),1.0,.45,fc=LIGHT,ec=SLATE,lw=.8));ax.plot([2.4,3.5],[2.3,2.3],color=SLATE,lw=.6);ax.scatter([3.14],[2.4],s=12,c=TEAL)
 arrow(1.82,2.22,2.08,2.22)
 card(4.58,2.75,3.0,1.0,'Direct recovery prediction','Archive: history / last observation / policy')
 ax.text(8.82,3.18,'Recovery errors\n& option coverage',ha='center',va='center',fontsize=7.6,color=NAVY)
 arrow(7.62,3.2,7.94,3.2)
 ax.plot([3.83,4.12,4.12],[2.6,2.6,3.23],color=SLATE,lw=1);arrow(4.12,3.23,4.55,3.23)
 ax.text(4.12,3.48,'Archive',ha='center',va='bottom',fontsize=6.8,color=SLATE)
 card(4.58,1.08,1.7,1.35,'Learn & imagine','Short prefix\nFull-contract readout',TEAL)
 for x in [4.91,5.43,5.95]:ax.add_patch(Circle((x,1.85),.09,fc='white',ec=TEAL,lw=1))
 arrow(5.02,1.85,5.32,1.85,TEAL);arrow(5.54,1.85,5.84,1.85,TEAL)
 card(6.53,1.08,1.5,1.35,'Checked teacher','Rank candidates\nVerify shortlist')
 for yy in [1.68,1.85,2.02]:
  ax.plot([6.78,7.55],[yy,yy],color=SLATE,lw=1);ax.scatter([7.75],[yy],c=TEAL,s=10)
 card(8.28,1.08,1.65,1.35,'Imitate & execute','High-level choice\nFeedback controller')
 ax.add_patch(Circle((9.12,1.85),.23,ec=NAVY,fc='white',lw=1))
 for dx,dy in [(0,.19),(-.16,-.1),(.16,-.1)]:ax.plot([9.12,9.12+dx],[1.85,1.85+dy],c=NAVY,lw=.8)
 arrow(3.83,1.8,4.55,1.8,TEAL);arrow(6.30,1.8,6.51,1.8);arrow(8.05,1.8,8.26,1.8)
 ax.text(4.17,1.90,'Controlled\ncohorts',ha='center',va='bottom',fontsize=6.5,color=TEAL)
 ax.plot([2.95,2.95,7.28,7.28],[1.37,.76,.76,1.02],c=TEAL,lw=.8,ls='--');arrow(7.28,.91,7.28,1.06,TEAL)
 ax.text(5.10,.78,'independent reference outcomes for checking',ha='center',va='bottom',fontsize=6.8,color=TEAL,bbox=dict(fc='white',ec='none',pad=1))
 ax.plot([9.12,9.12,2.5,2.5],[1.05,.28,.28,1.18],c=NAVY,lw=.9);arrow(2.5,1.15,2.5,1.37,NAVY)
 ax.text(6.0,.31,'Earlier motorway aggregation: label learner-visited histories, then refit',ha='center',va='bottom',fontsize=6.9,color=NAVY,bbox=dict(fc='white',ec='none',pad=1))
 fig.subplots_adjust(left=0,right=1,top=1,bottom=0);save(fig,'framework_v2')

# Use the supplied structured-target drawing with the same measured numbers.
def structured():
 fig=plt.figure(figsize=(3.45,3.05))
 ax=fig.add_axes([.08,.69,.86,.27]);ax.set(xlim=(6.00,7.15),ylim=(-.15,1.1));ax.axis('off')
 ax.add_patch(Rectangle((6.14,.30),.66,.15,fc=LIGHT,ec='none'))
 ax.plot([6.14,6.8],[.375,.375],color=SLATE,lw=1.6)
 for y,c in [(.61,TEAL),(.20,NAVY)]:ax.plot([6.8,7.14],[.375,y],color=c,lw=1.2)
 for x in [6.14,6.22,6.8]:ax.plot([x,x],[.26,.48],c=SLATE,lw=.8)
 ax.scatter([6.22],[.375],c=TEAL,s=18,zorder=3)
 ax.text(6.14,.19,'Decision\n6.14 s',ha='center',va='top',fontsize=7)
 ax.annotate('Shared minimum\n6.22 s',(6.22,.48),(6.36,1.02),ha='center',va='top',fontsize=7,arrowprops={'arrowstyle':'-','color':SLATE,'lw':.6})
 ax.text(6.8,.09,'New command\n6.80 s',ha='center',va='top',fontsize=7)
 ax=fig.add_axes([.39,.14,.59,.45]);labels=['Original scalar','Continuation\nscalar','Original\ncomponents','Continuation +\nterminal components'];values=[0,333,391,391]
 for j,(lab,v) in enumerate(zip(labels,values)):
  ax.barh(3-j,v,color=TEAL if j>=2 else SLATE,height=.48,zorder=2);ax.text(v+8,3-j,f'{v}/391',va='center',fontsize=7.4,color=NAVY)
 ax.set_yticks(range(4),labels[::-1]);ax.tick_params(axis='y',length=0,labelsize=7.3);ax.set_xlim(0,495);ax.set_xticks([0,200,400]);ax.tick_params(axis='x',labelsize=7);ax.set_xlabel('Pairs distinguished',fontsize=8)
 for s in ['left','top','right']:ax.spines[s].set_visible(False)
 ax.grid(axis='x',color=LIGHT,lw=.6,zorder=0);save(fig,'structured_targets')
if __name__=='__main__':framework();structured();print('Generated framework and structured-target figures.')
