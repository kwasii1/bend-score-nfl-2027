from common import *
c=pd.read_parquet('cache/combine_lr.parquet').merge(T[BASE],on=['nfl_id','draft_year']); c=c[c.drill_type.str.startswith('SKILL')]
for s in 'LR':
    c['lat'+s]=c['lat'+s].where(c['n'+s]>=5); c['z'+s]=c.groupby(['drill_name','draft_year','combine_position'])['lat'+s].transform(lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if len(s)>=8 else np.nan)
# drills run to either side: only use attempts where both turn directions were recorded
c=c.dropna(subset=['zL','zR']); c['gap']=c.zL-c.zR; pd_=c.groupby(['nfl_id','combine_position','drill_name']).gap.mean().reset_index()
g=pd.concat([pd.read_parquet(f'cache/game_lr_{y}.parquet') for y in(2023,2024,2025)]); d=load(['lined_up_position','play_direction','route_ran','coverage_assignment','pass_result','down','team_coverage_type'],['WR','DB','TE','OL','DL'],pl.col('down').is_not_null()).merge(g,on=['nfl_id','game_id','play_id'])
for s in 'LR': d['lat'+s]=d['lat'+s].where(d['n'+s]>=5)
d=d.dropna(subset=['latL','latR']); d['side']=np.where(d.play_direction=='left',53.3-d.y0,d.y0); d['ispass']=d.pass_result.notna()*1.; d['raw']=(d.latL-d.latR).clip(-8,8)
rng=np.random.default_rng(0); o=[]; J=[]
for p in['WR','DB','TE','OL','DL']:
    q=pd_[pd_.combine_position==p]; W=q.pivot(index='nfl_id',columns='drill_name',values='gap'); W=W.loc[:,W.notna().sum()>=20]; rr=[]
    for _ in range(200): i=rng.permutation(W.shape[1]); h=len(i)//2; rr.append(W.iloc[:,i[:h]].mean(axis=1).corr(W.iloc[:,i[h:]].mean(axis=1)))
    x=d[d.combine_position==p].copy(); x['gap']=resid(x,'raw',['side','lined_up_position','route_ran','coverage_assignment','ispass','down','season','team_coverage_type']); r,n=split(x,'gap',40)
    G=x.groupby('nfl_id').gap.mean()[x.groupby('nfl_id').size()>=80]; j=T[T.combine_position==p].merge(W.mean(axis=1).rename('d_gap'),left_on='nfl_id',right_index=True).merge(G.rename('n_gap'),left_on='nfl_id',right_index=True); J.append(j)
    o.append(dict(pos=p,drill_rel=sb(np.nanmean(rr)),game_rel=r,n_game=n,**{k:v for k,v in part(j,'d_gap','n_gap').items() if k in('r','lo','hi','p','n')}))
J=pd.concat(J); o.append(dict(pos='ALL',**{k:v for k,v in part(J,'d_gap','n_gap').items() if k in('r','lo','hi','p','n')})); o=pd.DataFrame(o).round(3); print(o.to_string(index=False)); o.to_csv('tables/left_right.csv',index=False)
