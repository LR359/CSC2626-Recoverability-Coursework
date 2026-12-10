"""Calibrated screening model, never a reference label or hidden-future oracle.

Dynamic bicycle with fitted cornering stiffness, measured actuator lag, grade,
speed-dependent longitudinal response, and a low-speed kinematic fallback.
The model is intentionally separate from the CARLA outcome evaluator.
"""
import json,gzip,math
from pathlib import Path
import numpy as np
from .common import open_trace,ROOT,BASE,G,write,digest

def traces(prefix):
 for p in sorted((BASE/'runs').glob(prefix+'*')):
  if (p/'trace.jsonl.gz').exists():yield p,[json.loads(l) for l in open_trace(str(p/'trace.jsonl.gz'),'rt')]

def fit():
 samples=[];lateral=[];steering=[];files=[]
 physics=json.loads((BASE/'runs/q07_110_combined/physics.json').read_text())['ego'];m=physics['mass']
 wheel=np.array([w['position'] for w in physics['wheels']]);wheelbase=float(np.linalg.norm(wheel[:2].mean(0)-wheel[2:].mean(0))/100.);lf=wheelbase*.5;lr=wheelbase-lf;iz=m*(lf*lf+lr*lr)*.8
 for p,rows in traces('q07_'):
  if 'hold' not in p.name and 'accel' not in p.name and 'brake' not in p.name and 'strong' not in p.name and 'combined' not in p.name and 'turn' not in p.name:continue
  files.append(dict(path=str(p.relative_to(ROOT)),sha256=digest(p/'trace.jsonl.gz')))
  for prev,r in zip(rows,rows[1:]):
   e=r['actors']['ego'];old=prev['actors']['ego'];dt=r['post_time_s']-prev['post_time_s'];v=old['road_velocity'][0]
   if r['post_time_s']<.4 or v<5:continue
   req=r['control_info']['ego']['projected_acceleration'][0];ax=old['road_acceleration'][0];nax=e['road_acceleration'][0];grade=math.sin(math.radians(old['road_rotation_deg'][0]))
   samples.append([req,v,grade,ax,(nax-ax)/dt])
   delta=math.radians(np.mean(old['physical_front_wheel_angles_deg']));vy=old['road_velocity'][1];yaw=old['yaw_rate_radps'];af=delta-math.atan2(vy+lf*yaw,v);ar=-math.atan2(vy-lr*yaw,v)
   if abs(delta)>.001 and abs(e['road_acceleration'][1])<8:
    lateral.append(([af,ar],m*e['road_acceleration'][1]));lateral.append(([lf*af,-lr*ar],iz*(e['yaw_rate_radps']-yaw)/dt))
   ay=r['control_info']['ego']['projected_acceleration'][1];desired=math.atan(2.85*ay/max(v*v,4.));steering.append([desired,delta])
 data=np.array(samples);x=np.column_stack([data[:,0],data[:,0]*data[:,1]/30.,np.ones(len(data)),data[:,1]/30.,data[:,2]])
 fits=[]
 for tau in [.08,.12,.2,.3,.5,.8]:
  y=data[:,3]+tau*data[:,4];coef=np.linalg.lstsq(x,y,rcond=None)[0];err=data[:,3]+.02/tau*(x@coef-data[:,3])-(data[:,3]+.02*data[:,4]);fits.append((float(np.mean(err**2)),tau,coef))
 loss,tau,coef=min(fits,key=lambda z:z[0]);latx=np.array([a for a,b in lateral]);laty=np.array([b for a,b in lateral]);stiff=np.linalg.lstsq(latx,laty,rcond=None)[0];stiff=np.clip(stiff,10000.,300000.)
 sr=np.array(steering);gain=float(np.clip(np.dot(sr[:,0],sr[:,1])/max(1e-6,np.dot(sr[:,0],sr[:,0])),.3,1.5))
 cfg=dict(schema='mission13.screening_model.v1',mass=m,wheelbase=wheelbase,lf=lf,lr=lr,yaw_inertia_assumed=iz,
  cornering_stiffness_N_per_rad=stiff.tolist(),longitudinal_tau=tau,longitudinal_coefficients=coef.tolist(),
  steering_gain=gain,steering_tau_s=.06,road_wheel_rate_radps=.25,force_capability_mu=1.0,
  capability_note='Conservative screening force bound, not a measured friction coefficient; original CARLA tire/friction parameters unchanged.',
  fitting_runs=files,one_step_train_rmse_mps2=math.sqrt(loss),grade_drag_note='Grade enters longitudinal response fit; tire-load approximation cos(grade), drag residual absorbed in speed response. No pure-tire-force claim.',
  time_step_s=.05,actor_model='Observed velocity/deceleration only; clamp acceleration to [-6,2], decay after 2 s. Hidden unobserved objects remain unknown.',
  screen_allowance_m=3.,screen_allowance_mps2=1.,hard_labels_from_model=False)
 # Entire fine-step runs are held out; tests are conditional one-step diagnostics,
 # not a guarantee of free-running 20-second prediction.
 errors=[]
 for p,rows in traces('q08_'):
  for prev,r in zip(rows,rows[1:]):
   e=prev['actors']['ego'];v=e['speed_mps'];dt=r['post_time_s']-prev['post_time_s']
   if v<5 or r['post_time_s']<.4:continue
   req=r['control_info']['ego']['projected_acceleration'][0];f=np.array([req,req*v/30.,1.,v/30.,math.sin(math.radians(e['road_rotation_deg'][0]))]);pred=e['road_acceleration'][0]+dt/tau*(float(f@coef)-e['road_acceleration'][0]);errors.append(pred-r['actors']['ego']['road_acceleration'][0])
 cfg['heldout_conditional_ax_rmse']=float(np.sqrt(np.mean(np.array(errors)**2)));cfg['heldout_conditional_ax_abs_p99']=float(np.percentile(np.abs(errors),99));cfg['qualification_scope']='Conditional isolated response only. Long-horizon uncertainty retained; no proposal is accepted without full physical execution.'
 write(ROOT/'configs/mission13/screening_model.json',cfg);return cfg

class Model:
 def __init__(self,device='cuda'):
  import torch
  self.t=torch;self.device=device;self.c=json.loads((ROOT/'configs/mission13/screening_model.json').read_text());self.coef=torch.tensor(self.c['longitudinal_coefficients'],device=device)
 def rollout(self,packet,parameters,family,command_delay=.2):
  """Return feasibility-first surrogate and finite predicted margins, batched.
  parameters: four brake knots, duration, delay, headway, stage, countersteer.
  No simulator role/world/template or future trajectory input is accepted.
  """
  T=self.t;p=T.as_tensor(parameters,dtype=T.float32,device=self.device);n=len(p);c=self.c;dt=c['time_step_s'];e=packet['ego'];horizon=packet['remaining_horizon_s'];v=T.full((n,),e['speed_mps'],device=self.device);s=T.zeros_like(v);d=T.full_like(v,e['d_m']);vy=T.full_like(v,e['road_velocity'][1]);yaw=T.full_like(v,e['yaw_rad']-e['road_heading_rad']);r=T.full_like(v,e['yaw_rate_radps']);ax=T.full_like(v,e['road_acceleration'][0]);delta=T.zeros_like(v);ay=T.zeros_like(v);minclear=T.full_like(v,100.);minroad=T.full_like(v,100.);minenv=T.full_like(v,100.);term=T.full_like(v,100.);abort=T.zeros(n,dtype=T.bool,device=self.device);effort=T.zeros_like(v)
  families=['B','F','R','BR','L','RA'];codes=T.tensor([families.index(family)]*n if isinstance(family,str) else [families.index(f) for f in family],device=self.device);isB=codes==0;isF=codes==1;isBR=codes==3;isL=codes==4;isRA=codes==5;turn=~(isB|isF);direction=T.where(isL,-3.5,T.where(turn,3.5,0.));receiving_lane=T.where(isL,-3.5,3.5);knot_times=T.tensor([0.,.7,1.5,3.],device=self.device)
  # A stale track is propagated from its last permitted measurement only.
  obs=packet.get('memory',packet['objects']);objects=[]
  for a in obs:
   age=packet['delivery_time_s']-a['capture_time_s']
   if age>1.:continue
   objects.append([a['s_m']-e['s_m']+a['speed_mps']*age,a['d_m'],a['speed_mps'],max(-6.,min(2.,a.get('observed_long_accel_mps2') or 0.)),a['extent'][0],a['extent'][1]])
  objects=T.tensor(objects or [[10000.,0.,0.,0.,2.,1.]],device=self.device);os=objects[:,0].clone();ov=objects[:,2].clone();ox=objects[:,3];od=objects[:,1];hx=objects[:,4]+e['extent'][0];hy=objects[:,5]+e['extent'][1];grade=math.sin(math.radians(e['road_rotation_deg'][0]));coef=self.coef;cf,cr=c['cornering_stiffness_N_per_rad'];lf,lr=c['lf'],c['lr'];laststeer=T.zeros_like(v);contact=T.zeros(n,dtype=T.bool,device=self.device);first_closing=T.zeros_like(v)
  for step in range(int(math.ceil(horizon/dt))):
   t=step*dt;tau=t-command_delay-p[:,5];stage=T.where(isBR,p[:,7],T.zeros_like(v));u=T.clamp((tau-stage)/p[:,4],0,1);q=u**3*(10-15*u+6*u*u);target=direction*q;target=target-T.clamp(p[:,8]*vy,-.7,.7)
   kt=T.clamp(tau,min=0.);idx=T.bucketize(kt,knot_times[1:]).clamp(max=2);times=knot_times;weight=T.clamp((kt-times[idx])/(times[idx+1]-times[idx]),0,1);brake=p.gather(1,idx[:,None])[:,0]*(1-weight)+p.gather(1,(idx+1)[:,None])[:,0]*weight
   desired=T.clamp((e['speed_mps']-v)*1.5,-3.,3.);active=tau>=0
   desired=T.where(active & (isB | (turn & (tau<T.maximum(T.ones_like(v),p[:,4]+.3)))),-brake*G,desired)
   ds=os[None,:]-s[:,None];longgap=ds-hx;current=(abs(od[None,:]-d[:,None])<hy+.2)&(longgap>0)
   receiving=(abs(od[None,:]-receiving_lane[:,None])<hy+.2)&(longgap>0)
   rg=T.where(receiving,longgap,T.full_like(longgap,1e6)).min(1).values;cg=T.where(abs(od[None,:])<hy+.2,longgap,T.full_like(longgap,1e6)).min(1).values;abort|=isRA&(d>.5)&(d<2.5)&(rg<T.maximum(v,T.full_like(v,8.)))&(cg>1.5*v);target=T.where(abort,T.zeros_like(target),target)
   mask=current | (receiving & ~isF[:,None]);follow=.7*(longgap-(5.+p[:,6,None]*v[:,None]))-1.2*(v[:,None]-ov[None,:]);follow=T.where(mask,follow,T.full_like(follow,3.)).min(1).values;desired=T.where(active & ~isB,T.minimum(desired,T.maximum(-brake*G,follow)),desired)
   look=T.clamp(v*.65,min=6.);alpha=T.atan2(target-d,look)-yaw;wantay=2*T.sin(alpha)/look*T.clamp(v*v,min=4.);budget=T.where(v<27.8,8.3,T.clamp(8.3-.16*(v-27.8),min=6.2));wantay=T.clamp(wantay,-8.5,8.5);desired=T.minimum(desired,T.full_like(v,3.));desired=T.maximum(desired,-budget);norm=T.sqrt(desired**2+wantay**2);scale=T.minimum(T.ones_like(v),budget/T.clamp(norm,min=.001));desired*=scale;wantay*=scale;desired=T.clamp(desired,min=-T.sqrt(T.clamp(budget**2-T.maximum(abs(wantay),abs(ay))**2,min=0.)))
   desired=T.where(v<3.,T.minimum(desired,T.full_like(v,.75)),desired)
   wantdelta=T.atan(2.85*wantay/T.clamp(v*v,min=4.))*c['steering_gain'];delta+=T.clamp((wantdelta-delta)*dt/c['steering_tau_s'],-c['road_wheel_rate_radps']*dt,c['road_wheel_rate_radps']*dt)
   equilibrium=coef[0]*desired+coef[1]*desired*v/30.+coef[2]+coef[3]*v/30.+coef[4]*grade;ax+=dt/c['longitudinal_tau']*(equilibrium-ax);ax=T.where((v<5)&(desired<0),-T.minimum(v*1.2,T.full_like(v,1.5)),ax);ax=T.where((v<.1)&(desired<0),T.zeros_like(ax),ax)
   if t<command_delay:ax=T.full_like(ax,e['road_acceleration'][0])
   vv=T.clamp(v,min=8.);af=delta-T.atan2(vy+lf*r,vv);ar=-T.atan2(vy-lr*r,vv);forcebudget=c['mass']*T.sqrt(T.clamp((G*math.sqrt(1-grade**2))**2-ax**2,min=0.));ff=T.clamp(cf*af,-forcebudget*lr/(lf+lr),forcebudget*lr/(lf+lr));fr=T.clamp(cr*ar,-forcebudget*lf/(lf+lr),forcebudget*lf/(lf+lr));ay=(ff+fr)/c['mass'];rdot=(lf*ff-lr*fr)/c['yaw_inertia_assumed'];r+=dt*rdot;vy+=dt*(ay-v*r);r=T.where(v<8.,v*T.tan(delta)/(lf+lr),r);vy=T.where(v<8.,T.zeros_like(vy),vy);ay=T.where(v<8.,v*r,ay);yaw+=dt*r;d+=dt*(v*T.sin(yaw)+vy*T.cos(yaw));s+=dt*(v*T.cos(yaw)-vy*T.sin(yaw));v=T.clamp(v+dt*ax,min=0.);effort+=dt*(abs(ax)+abs(delta-laststeer)/dt);laststeer=delta.clone()
   oa=ox if t<2. else ox*math.exp(-(t-2.));newov=T.clamp(ov+dt*oa,min=0.);os+=dt*(ov+newov)*.5;ov=newov
   dx=abs(os[None,:]-s[:,None])-hx;dy=abs(od[None,:]-d[:,None])-hy;clear=T.sqrt(T.clamp(dx,min=0)**2+T.clamp(dy,min=0)**2).min(1).values;overlap=(dx<0)&(dy<0);newcontact=overlap.any(1)&~contact;closing=T.where(overlap,abs(v[:,None]-ov[None,:]),T.zeros_like(dx)).max(1).values;first_closing=T.where(newcontact,closing,first_closing);contact|=overlap.any(1);minclear=T.minimum(minclear,clear);minroad=T.minimum(minroad,5.25-abs(d)-e['extent'][1]);margin=T.minimum(G-T.sqrt(ax*ax+ay*ay),G*.5-ax);minenv=T.minimum(minenv,margin)
   if t>=horizon-3.:
    front=(os[None,:]-s[:,None]-hx);spacing=T.where((abs(od[None,:]-d[:,None])<hy+.3)&(front>0),front-T.maximum(v[:,None],3+.2*v[:,None]+T.clamp(v[:,None]**2-ov[None,:]**2,min=0)/17),T.full_like(front,100.)).min(1).values;stable=T.minimum(.4-abs(vy),.1-abs(yaw))*10;term=T.minimum(term,T.minimum(spacing,stable))
  # Hard violation penalties dominate preferences. Screening bounds are inflated;
  # these are surrogate margins, NEVER measured supported/refuted labels.
  violation=T.clamp(.3+c['screen_allowance_m']-minclear,min=0)+T.clamp(.05-minroad,min=0)+T.clamp(c['screen_allowance_mps2']-minenv,min=0)+T.clamp(-term,min=0)+20*contact.float()+.05*first_closing**2;score=1e4*violation-s*.01+effort*.001
  return score,dict(clearance=minclear,road=minroad,envelope=minenv,terminal=term,contact=contact,progress=s,uncertain=(minclear<3.3)|(minenv<1.)|(term<0))

if __name__=='__main__':print(json.dumps(fit(),indent=2))
