import json,gzip
from pathlib import Path
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from video_replica_1034.visual_metrics import project
base=Path('reports/video_replica_1034');out=base/'v3';a=json.load(open(base/'V3_VALIDATION.json'));p=base/'runs'/a['selected_run']
r=[json.loads(l) for l in gzip.open(p/'trace.jsonl.gz','rt')];cams=json.load(open(p/'camera_geometry.json'))['dashcam'];c=min(cams,key=lambda x:abs(x['time_s']-4.5));row=next(x for x in r if x['frame']==c['frame'])
source={'A: left SUV':[150,463,350,566],'B: cut-out MPV':[432,475,509,539],'C: braking right SUV':[610,453,833,650]}
sim={label:project(row['actors'][role],c) for label,role in [('A: left SUV','left_mid_suv'),('B: cut-out MPV','cutout_lead'),('C: braking right SUV','right_lead_suv')]}
fig,axs=plt.subplots(2,1,figsize=(12.8,14.4),facecolor='#101b24')
for ax,img,boxes,title in zip(axs,[base/'reference_v3/source_4.5.png',out/'carla_4_5.jpg'],[source,sim],['Original dashcam at 4.50 s','CARLA revision 3 at 4.48 s']):
 ax.imshow(plt.imread(img));ax.set_xlim(0,1280);ax.set_ylim(720,0);ax.axis('off');ax.set_title(title,color='white',fontsize=17,pad=10)
 for (label,b),color in zip(boxes.items(),['#5affb4','#ffe35b','#69c7ff']):
  x,y,x2,y2=b;ax.add_patch(Rectangle((x,y),x2-x,y2-y,fill=False,edgecolor=color,linewidth=1.7))
  # Separate label rows so the neighboring vehicles remain unobscured.
  label_y=420 if label.startswith('B') else 390
  ax.annotate(label,xy=((x+x2)/2,y),xytext=((x+x2)/2,label_y),ha='center',color=color,fontsize=10,fontweight='bold',bbox=dict(facecolor='#101b24',edgecolor='none',alpha=.9,pad=4),arrowprops=dict(arrowstyle='-',color=color,lw=1.5))
fig.subplots_adjust(left=0,right=1,bottom=.01,top=.975,hspace=.08);fig.savefig(out/'actor_identity_comparison.png',dpi=125,facecolor=fig.get_facecolor());plt.close(fig)
