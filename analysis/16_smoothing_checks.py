"""Does the drill-to-game link survive other smoothing windows, percentiles, snap minimums and rookie-season data only? (Check first written by the independent reviewer.)"""
import polars as pl,pandas as pd,numpy as np,sys,kinematics as K_
from common import part,resid,load,T
SM=[1,3,5,7]; k=['draft_year','nfl_id','event_id']; g=['nfl_id','game_id','play_id']
def lat(df,keys,m):
    r=pl.col('dir').radians(); df=df.with_columns(vx=pl.col('s')*r.sin(),vy=pl.col('s')*r.cos())
    if m>1: df=df.with_columns([pl.col(c).rolling_mean(m,center=True,min_samples=1).over(keys) for c in('vx','vy')])
    df=df.with_columns(v=(pl.col('vx')**2+pl.col('vy')**2).sqrt()); n=lambda c,j:pl.col(c).shift(j).over(keys)
    df=df.with_columns(cr=n('vx',1)*n('vy',-1)-n('vy',1)*n('vx',-1),dt_=n('vx',1)*n('vx',-1)+n('vy',1)*n('vy',-1)).with_columns(al=pl.col('v')*pl.arctan2('cr','dt_').abs()/.2)
    return df.group_by(keys).agg([pl.col('al').quantile(q).alias(f'q{int(q*100)}_{m}') for q in(.9,.95,.99)]+[pl.len().alias('n')])
c=pl.read_parquet('cache/combine_tracking.parquet').filter((pl.col('entity_type')=='PLAYER')&pl.col('drill_type').str.starts_with('SKILL')).with_columns(ts=pl.col('time').str.to_datetime(),drill_name=pl.col('drill_name').replace({'SPEED_OUT_LEFT':'SPEED_OUT_ROUTE_LEFT','OVER_THE_SHOULDER_ADJUST':'OVER_SHOULDER_ADJUST'})).sort(k+['ts'])
info=c.group_by(k).agg(pl.col('drill_name').first()); E=info
for m in SM: E=E.join(lat(c,k,m).drop('n'),on=k)
e=E.to_pandas().merge(T[['nfl_id','combine_position','draft_year']],on=['nfl_id','draft_year']); V=[a for a in e if a[0]=='q' and a[1].isdigit()]
bad=['BLOCK_EXPLOSION','LINE','LINE_DRILL','GO_ROUTE_RIGHT','OVER_SHOULDER_ADJUST','END_ZONE_FADE_RIGHT','RED_ZONE_FADE_RIGHT','PASS_RUSH_DROP']; e=e[~e.drill_name.isin(bad)]
for v in V: e[v]=e.groupby(['drill_name','draft_year','combine_position'])[v].transform(lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if len(s)>=8 else np.nan)
cs=e.groupby(['nfl_id','drill_name'])[V].mean().groupby('nfl_id').mean().add_prefix('c_')
END=['pass_arrived','pass_outcome_caught','pass_outcome_incomplete','pass_outcome_interception','pass_outcome_touchdown','qb_sack','qb_strip_sack','tackle','out_of_bounds','touchdown','fumble','qb_slide','qb_kneel','qb_spike']
sid=T.nfl_id[T.combine_position.isin(['WR','DB','TE'])].to_list(); L=[]
for y in(2023,2024,2025):
    t=pl.scan_parquet(f'cache/game_tracking_{y}.parquet').filter(pl.col('nfl_id').is_in(sid)).join(pl.scan_parquet('cache/games.parquet').filter(pl.col('season_type')=='REG').select('game_id'),on='game_id',how='semi').select(g+['time','event','s','dir']).with_columns(ts=pl.col('time').str.to_datetime()).collect()
    t=t.join(t.filter(pl.col('event').is_in(['ball_snap','snap_direct'])).group_by(g).agg(t0=pl.col('ts').min()),on=g).filter(pl.col('ts')>=pl.col('t0')); t=t.join(t.filter(pl.col('event').is_in(END)).group_by(g).agg(t1=pl.col('ts').min()),on=g,how='left').filter((pl.col('ts')<=pl.col('t1').fill_null(pl.col('t0')+pl.duration(seconds=8)))&(pl.col('ts')<=pl.col('t0')+pl.duration(seconds=8))&(pl.col('s').max().over(g)<=12.5)).sort(g+['ts'])
    o=None
    for m in SM: q=lat(t,g,m); o=q if o is None else o.join(q.drop('n'),on=g)
    L.append(o)
G=pl.concat(L).filter(pl.col('n')>=10).to_pandas()
rt=['lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','down','yards_to_go','cushion','coverage_assignment']
d=pd.concat([load(rt,['WR','TE'],pl.col('route_ran').is_not_null()&(pl.col('route_ran')!='SCREEN')),load(rt,['DB'],pl.col('coverage_assignment').is_not_null())]).merge(G,on=g)
use=['q95_1','q95_3','q95_5','q95_7','q90_3','q99_3']
for v in use:
    d['r_'+v]=0.
    for p,i in d.groupby('combine_position').groups.items(): d.loc[i,'r_'+v]=resid(d.loc[i],v,rt+['season','n'])
O=[]
def go(v,mn,cv=None,dd=d):
    a=dd.groupby('nfl_id')['r_'+v].agg(['mean','size']); a=a[a['size']>=mn]['mean'].rename('G'); M=T.merge(a,left_on='nfl_id',right_index=True).merge(cs,left_on='nfl_id',right_index=True); return part(M,'c_'+(cv or v),'G')
def show(l,q): O.append(dict(check=l,**{a:q[a] for a in('n','r','lo','hi','p')})); print(l,q['n'],round(q['r'],3),round(q['lo'],2),round(q['hi'],2))
for v in use: show(v,go(v,80))
for mn in(25,50,80,150,300): show(f'min snaps {mn}',go('q95_3',mn))
fs=d.merge(T[['nfl_id','draft_year']],on='nfl_id'); show('rookie season only',go('q95_3',50,dd=fs[fs.season==fs.draft_year])); pd.DataFrame(O).round(3).to_csv('tables/smoothing_checks.csv',index=False) 
