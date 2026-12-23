import polars as pl, numpy as np
from scipy.optimize import curve_fit
from kinematics import *
t=pl.read_parquet('cache/combine_tracking.parquet').filter(pl.col('entity_type')=='PLAYER').with_columns(ts=pl.col('time').str.to_datetime(),
  drill_name=pl.col('drill_name').replace({'LINE':'LINE_DRILL','PASS_PRO-MIRROR_DRILL':'PASS_PRO_MIRROR_DRILL','SPEED_OUT_LEFT':'SPEED_OUT_ROUTE_LEFT','OVER_THE_SHOULDER_ADJUST':'OVER_SHOULDER_ADJUST'}))
K=['draft_year','nfl_id','event_id']
t=add_kin(t.sort(K+['ts']),K)
ev=t.group_by(K+['drill_type','drill_name','attempt']).agg([pl.len().alias('n')]+AGG+[(pl.col('v')*.1).sum().alias('path')]).with_columns(dur=pl.col('n')*.1)
ev.write_parquet('cache/combine_events.parquet')
# 40-yard dash: mono-exponential sprint profile v(t)=V0(1-exp(-(t+t0)/tau))
w=dict(pl.read_parquet('cache/combine_results.parquet').select('nfl_id','combine_weight').rows())
rows=[]
for (yr,pid,e),g in t.filter(pl.col('drill_type')=='FORTY_YARD_DASH').group_by(K,maintain_order=True):
    s=g['s'].to_numpy(); tt=np.arange(len(s))*.1; x=np.r_[0,np.cumsum((s[1:]+s[:-1])/2*.1)]
    if len(s)<40 or s.max()<7: continue
    try:(V,tau,t0),_=curve_fit(lambda t,V,tau,t0:V*(1-np.exp(-(t+t0)/tau)),tt,s,p0=[10,1.2,.1],bounds=([6,.3,0],[14,3,.6]))
    except RuntimeError: continue
    rm=np.sqrt(np.mean((V*(1-np.exp(-(tt+t0)/tau))-s)**2)); at=lambda d:np.interp(d,x,tt)
    V0=V*.9144; F0=V0/tau
    rows.append((yr,pid,e,V,tau,F0,F0*V0/4,F0*V0/4*w[pid]*.4536,s.max(),at(10),at(20)-at(10),at(35)-at(20),x[np.argmax(s>=.9*s.max())],(s.max()-s[-1]),rm,x[-1]))
f=pl.DataFrame(rows,schema=K+['f40_V0','f40_tau','f40_F0','f40_Pkg','f40_Pabs','f40_vmax','f40_t0_10','f40_t10_20','f40_t20_35','f40_d90','f40_fade','f40_rmse','f40_len'],orient='row')
f.write_parquet('cache/forty_events.parquet'); print(f.describe())
print(ev.group_by('drill_name').agg(pl.col('n_cuts').mean(),pl.col('cut_keep').mean(),pl.col('cut_entry').mean(),pl.len()).sort('n_cuts'))
