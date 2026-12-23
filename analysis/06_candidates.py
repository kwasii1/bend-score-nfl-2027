"""Stress tests for the three candidate directions."""
import pandas as pd, numpy as np, polars as pl
from scipy import stats
T=pd.read_parquet('cache/player_table.parquet'); T['log_w']=np.log(T.combine_weight); rng=np.random.default_rng(1)
def res(d,c,ctl):
    n=len(d); Z=[np.ones(n)]+[stats.rankdata(d[k]) for k in ctl]
    g=(d.combine_position+d.draft_year.astype(str)); Z+=[(g==u)*1. for u in sorted(g.unique())[1:]]
    Z=np.column_stack(Z); v=d.groupby('combine_position')[c].rank(pct=True).to_numpy(); return v-Z@np.linalg.lstsq(Z,v,rcond=None)[0],np.linalg.matrix_rank(Z)
def part(d,x,y,ctl=('combine_weight','combine_height'),B=2000):
    ctl=list(ctl); d=d[[x,y,'combine_position','draft_year']+ctl].dropna(); a,k=res(d,x,ctl); b,_=res(d,y,ctl); r=np.corrcoef(a,b)[0,1]; n=len(d)
    p=2*stats.t.sf(abs(r)*np.sqrt((n-k-1)/(1-r*r)),n-k-1); i=rng.integers(0,n,(B,n)); bs=[np.corrcoef(a[j],b[j])[0,1] for j in i]
    return dict(x=x,y=y,n=n,r=round(r,3),lo=round(np.quantile(bs,.025),2),hi=round(np.quantile(bs,.975),2),p=round(p,5))
sk=T[T.combine_position.isin(['WR','DB','TE'])]; ln=T[T.combine_position.isin(['OL','DL'])]
print('--1a pooled like-for-like, skill vs line')
F=['vmax','burst1s','acc95','dec95','lat95','cut_entry','cut_keep','cut_brake','cut_reaccel']; fam=[]
for nm,d in(('skill',sk),('line',ln)):
    for c in F: fam.append(dict(group=nm,**part(d,'sk_'+c,'g_'+c)))
    fam.append(dict(group=nm,**part(d,'f40_vmax','g_vmax')))
fam=pd.DataFrame(fam); fam['p_bonf']=(fam.p*len(fam)).clip(upper=1); print(fam.to_string(index=False)); fam.to_csv('tables/like_for_like_pooled.csv',index=False)
print('--1b cornering robustness'); R=[]
R.append(dict(t='base',**part(sk,'sk_lat95','g_lat95')))
R.append(dict(t='+40 top speed',**part(sk,'sk_lat95','g_lat95',('combine_weight','combine_height','f40_vmax'))))
R.append(dict(t='+drill vmax',**part(sk,'sk_lat95','g_lat95',('combine_weight','combine_height','sk_vmax'))))
R.append(dict(t='+draft pick',**part(sk,'sk_lat95','g_lat95',('combine_weight','combine_height','log_pick'))))
R.append(dict(t='+NGS athl.',**part(sk,'sk_lat95','g_lat95',('combine_weight','combine_height','ngs_athleticism_score'))))
for y in(2023,2024,2025): R.append(dict(t=f'class {y} only',**part(sk[sk.draft_year==y],'sk_lat95','g_lat95')))
for p in('WR','DB','TE'): R.append(dict(t=p,**part(sk[sk.combine_position==p],'sk_lat95','g_lat95')))
for x in('short_shuttle','three_cone','forty','ngs_athleticism_score'): R.append(dict(t='rival predictor',**part(sk,x,'g_lat95')))
R=pd.DataFrame(R); print(R.to_string(index=False)); R.to_csv('tables/cornering_robustness.csv',index=False)
print('--1c does cornering matter?')
for x,y in(('g_lat95','o_yprr'),('g_lat95','o_sep'),('g_lat95','o_target'),('sk_lat95','o_yprr'),('sk_lat95','o_sep'),('sk_lat95','o_target'),('sk_lat95','o_y1snaps')): print(part(T[T.combine_position=='WR'],x,y), part(T[T.combine_position=='WR'],x,y,('combine_weight','combine_height','log_pick'))['r'])
print('--2 pass rush: drill-level, edge vs interior')
ev=pd.read_parquet('cache/combine_events.parquet').replace({'drill_name':{'PASS_PRO-MIRROR_DRILL':'PASS_PRO_MIRROR_DRILL'}})
tr=['vmax','acc95','dec95','lat95','burst1s','cut_entry','cut_keep','cut_brake','cut_reaccel','dur','vmean']
def drill(dn,pos):
    e=ev[ev.drill_name.isin(dn)].merge(T[T.combine_position==pos][['nfl_id']],on='nfl_id'); 
    for c in tr: e[c]=e.groupby(['drill_name','draft_year'])[c].transform(lambda s:(s-s.mean())/s.std())
    return e
def tab(dn,pos,ys):
    e=drill(dn,pos); m=e.groupby('nfl_id')[tr].mean().add_prefix('d_').reset_index(); d=T[T.combine_position==pos].merge(m,on='nfl_id'); o=[]
    w=e.sort_values('event_id').groupby(['nfl_id'])[tr].agg(['first','last','size'])
    for c in tr:
        if d['d_'+c].notna().sum()<30: continue
        q=w[c]; q=q[q['size']>1]; rr=q['first'].corr(q['last']) if len(q)>20 else np.nan
        for y in ys:
            a=part(d,'d_'+c,y,B=200); a['r_draft']=part(d,'d_'+c,y,('combine_weight','combine_height','log_pick'),B=50)['r']; a['retest']=round(rr,2); o.append(a)
    return pd.DataFrame(o).sort_values('p')
D=T[T.combine_position=='DL']; print(D.groupby('nfl_position').agg(n=('nfl_id','size'),w=('combine_weight','mean'),press=('o_press','count')))
x=tab(['PASS_RUSH_DRILL'],'DL',['o_press','o_getoff','g_burst1s','g_lat95']); print(x.head(12).to_string(index=False)); x.to_csv('tables/dl_pass_rush_drill.csv',index=False)
D=D.assign(edge=np.where(D.combine_weight<285,'edge','interior'))
for g,d in D.groupby('edge'):
    for f in('sk_cut_brake','sk_cut_keep','ten_yd_split','f40_Pkg','forty'): print(g,part(d,f,'o_press',B=300),'draft-adj r',part(d,f,'o_press',('combine_weight','combine_height','log_pick'),B=50)['r'])
print('--3 OL drills'); x=tab(['PASS_PRO_MIRROR_DRILL'],'OL',['o_press','o_peakprob','g_lat95']); print(x.head(8).to_string(index=False)); y=tab(['PASS_RUSH_DROP'],'OL',['o_press','o_peakprob','g_burst1s','g_lat95']); print(y.head(8).to_string(index=False)); pd.concat([x.assign(drill='mirror'),y.assign(drill='drop')]).to_csv('tables/ol_drills.csv',index=False)
print('--4 sprint splits vs in-game top speed (skill)')
G4=pd.DataFrame([part(sk,f,'g_vmax') for f in('forty','ten_yd_split','f40_t0_10','f40_t10_20','f40_t20_35','f40_vmax')]); G4.to_csv('tables/sprint_segments.csv',index=False); print(G4)
