from common import *
from kinematics import add_kin
K=['draft_year','nfl_id','event_id']; sp=['WR','DB','TE']
t=pl.read_parquet('cache/combine_tracking.parquet').filter((pl.col('entity_type')=='PLAYER')&pl.col('drill_type').str.starts_with('SKILL')&pl.col('nfl_id').is_in(T.nfl_id[T.combine_position.isin(sp)].to_list())).with_columns(ts=pl.col('time').str.to_datetime(),drill_name=pl.col('drill_name').replace({'LINE':'LINE_DRILL','SPEED_OUT_LEFT':'SPEED_OUT_ROUTE_LEFT','OVER_THE_SHOULDER_ADJUST':'OVER_SHOULDER_ADJUST'}))
t=add_kin(t.sort(K+['ts']),K); e=t.group_by(K+['drill_name']).agg(p95=pl.col('al').quantile(.95),sw=pl.arctan2('cr','dt_').abs().filter(pl.col('v')>1.5).sum()/2).to_pandas().merge(T[BASE],on=['nfl_id','draft_year'])
tu=e.groupby('drill_name').sw.median(); e=e[e.drill_name.map(tu)>=np.radians(60)]; e['z']=e.groupby(['drill_name','draft_year','combine_position']).p95.transform(lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if len(s)>=8 else np.nan); e=e.dropna(subset=['z'])
m=e.groupby(['nfl_id','combine_position','drill_name']).z.mean().reset_index(); out=[]; it=[]
for p in sp:
    q=m[m.combine_position==p]; W=q.pivot(index='nfl_id',columns='drill_name',values='z'); k=W.notna().sum(axis=1); mu=W.mean(axis=1); s2=((W.sub(mu,axis=0))**2).sum().sum()/(k-1).sum(); t2=max(mu.var()-(s2/k).mean(),.01); sh=t2/(t2+s2/k); po=sh*(mu-mu.mean()); sd=np.sqrt(sh*s2/k); po=po; sd=np.sqrt(t2*(1-sh)); cdf=lambda v:stats.norm.cdf(v/np.sqrt(t2))*100
    out.append(pd.DataFrame(dict(pos=p,drills=k,score=cdf(po),lo80=cdf(po-1.28*sd),hi80=cdf(po+1.28*sd),reliability=sh)))
    for c in W:
        if W[c].notna().sum()>=20: it.append((p,c,W[c].corr(W.drop(columns=c).mean(axis=1)),W[c].notna().sum(),np.degrees(tu[c])))
S=pd.concat(out).reset_index().merge(T[['nfl_id','display_name','draft_year','draft_overall_pick','g_lat95','forty']],on='nfl_id'); S['nfl_pct']=S.groupby('pos').g_lat95.rank(pct=True)*100
print('median reliability',S.groupby('pos').reliability.median().round(2).to_dict(),'median 80% width',(S.hi80-S.lo80).groupby(S.pos).median().round(0).to_dict()); S.sort_values('score',ascending=False).round(2).to_csv('tables/cornering_scores.csv',index=False)
print(S.sort_values('score',ascending=False)[['display_name','pos','draft_year','draft_overall_pick','score','lo80','hi80','nfl_pct']].head(8).round(0).to_string(index=False)); print('corr(score,40 time)',round(S.score.corr(S.forty,method='spearman'),2))
v=S.dropna(subset=['nfl_pct']).copy(); v['third']=v.groupby('pos').score.transform(lambda s:pd.qcut(s,3,labels=False)); h=v.groupby('third').nfl_pct.agg(n='size',above=lambda s:(s>50).mean()*100,topq=lambda s:(s>75).mean()*100); print(h.round(0)); h.round(1).to_csv('tables/cornering_thirds.csv')
i=pd.DataFrame(it,columns=['pos','drill','item_rest','n','turning']).sort_values(['pos','item_rest'],ascending=[True,False]).round(2); print(i.to_string(index=False)); i.to_csv('tables/cornering_drills.csv',index=False)
