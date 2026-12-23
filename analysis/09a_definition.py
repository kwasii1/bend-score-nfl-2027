from common import *
from kinematics import add_kin
K=['draft_year','nfl_id','event_id']
t=pl.read_parquet('cache/combine_tracking.parquet').filter((pl.col('entity_type')=='PLAYER')&pl.col('drill_type').str.starts_with('SKILL')).with_columns(ts=pl.col('time').str.to_datetime(),drill_name=pl.col('drill_name').replace({'LINE':'LINE_DRILL','SPEED_OUT_LEFT':'SPEED_OUT_ROUTE_LEFT','OVER_THE_SHOULDER_ADJUST':'OVER_SHOULDER_ADJUST'}))
t=add_kin(t.sort(K+['ts']),K); a=pl.col('al')
e=t.group_by(K+['drill_name']).agg(p95=a.quantile(.95),p90=a.quantile(.90),p99=a.quantile(.99),mean=a.mean(),fast=a.filter(pl.col('v')>4).quantile(.95),sweep=pl.arctan2('cr','dt_').abs().filter(pl.col('v')>1.5).sum()/2).to_pandas().merge(T[BASE],on=['nfl_id','draft_year'])
D=['p95','p90','p99','mean','fast']; z=lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if len(s)>=8 else s*np.nan
for c in D: e['z_'+c]=e.groupby(['drill_name','draft_year','combine_position'])[c].transform(z)
turny=e.groupby('drill_name').sweep.median(); print('median total turning (deg):',np.degrees(turny).round().sort_values().to_dict())
e['z_p95_turning_drills']=e.z_p95.where(e.drill_name.map(turny)>=np.radians(60)); D+=['p95_turning_drills']
rng=np.random.default_rng(0); o=[]
for p in('WR','DB','TE'):
    for c in D:
        W=e[e.combine_position==p].pivot_table(index='nfl_id',columns='drill_name',values='z_'+c); W=W.loc[:,W.notna().sum()>=15]; r=[]
        for _ in range(200): i=rng.permutation(W.shape[1]); h=len(i)//2; r.append(W.iloc[:,i[:h]].mean(axis=1).corr(W.iloc[:,i[h:]].mean(axis=1)))
        o.append((p,c,sb(np.nanmean(r))))
o=pd.DataFrame(o,columns=['pos','definition','rel']).pivot(index='definition',columns='pos',values='rel'); o['mean']=o.mean(axis=1); o=o.sort_values('mean',ascending=False).round(3); print(o); o.to_csv('tables/cornering_definitions.csv')
best=o.index[0]; q=e.groupby(['nfl_id','drill_name'])[['z_'+c for c in D]].mean().groupby('nfl_id').mean().reset_index(); q['corner_best']=q['z_'+best]; q['corner_orig']=q.z_p95; q.to_parquet('cache/cornering.parquet'); print('chosen',best,'corr with original',q.corner_best.corr(q.corner_orig).round(3))
s=T[T.combine_position.isin(['WR','DB','TE'])].merge(q,on='nfl_id')
for c in('corner_orig','corner_best'): print(part(s,c,'g_lat95'))
