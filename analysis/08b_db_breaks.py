from common import *
S=['burst','t6','pedal','v_break']; e=pd.read_parquet('cache/combine_breaks.parquet').merge(T[BASE],on=['nfl_id','draft_year']); e=e[e.combine_position=='DB']; print(e.groupby('drill_name')[S].mean().round(2))
for v in S: e[v]=e.groupby(['drill_name','draft_year'])[v].transform(lambda s:(s-s.mean())/s.std()).clip(-3.5,3.5)
W={v:e.pivot_table(index='nfl_id',columns='drill_name',values=v) for v in S}
r45=e[e.drill_name.str.contains('45')].sort_values('event_id').groupby('nfl_id')[S].agg(['first','last','size'])
dr=pd.DataFrame({v:W[v].mean(axis=1) for v in S})
g=pd.concat([pd.read_parquet(f'cache/game_breaks_{y}.parquet') for y in(2023,2024,2025)]).rename(columns={'v_break':'vb'})
d=load(['coverage_assignment','lined_up_position','team_coverage_type','down','yards_to_go','cushion','pass_result'],['DB'],pl.col('coverage_assignment').is_not_null()).merge(g,on=['nfl_id','game_id','play_id']).rename(columns={'vb':'v_break'})
print('pedal-break snaps',len(d),'players',d.nfl_id.nunique()); cx=['coverage_assignment','lined_up_position','team_coverage_type','down','yards_to_go','cushion','season','t_break','pass_result']; rel=[]
for v in S:
    d[v]=resid(d,v,cx); q=r45[v]; q=q[q['size']>1]; c=W[v].corr().to_numpy()[np.triu_indices(3,1)].mean(); rr,n=split(d,v,10)
    rel.append(dict(trait=v,drill_consistency=3*c/(1+2*c),drill_retest45=q['first'].corr(q['last']),game=rr,n_game=n))
rel=pd.DataFrame(rel).round(2); print(rel.to_string(index=False)); rel.to_csv('tables/db_break_reliability.csv',index=False)
G=d.groupby('nfl_id')[S].mean()[d.groupby('nfl_id').size()>=25]
J=T[T.combine_position=='DB'].merge(dr.add_prefix('d_'),left_on='nfl_id',right_index=True).merge(G.add_prefix('n_'),left_on='nfl_id',right_index=True,how='left')
o=[dict(kind='primary' if v in('burst','t6') else 'exploratory',**part(J,'d_'+v,'n_'+v)) for v in S]
o+=[dict(kind='exploratory',**part(J,'d_'+v,y,('combine_weight','combine_height','log_pick'))) for v in S for y in('o_y1snaps','g_lat95','g_vmax')]
o+=[dict(kind='benchmark',**part(J,x,'n_'+v)) for v in('burst','t6') for x in('forty','vertical','ngs_athleticism_score')]
o=pd.DataFrame(o).round(4); print(o.to_string(index=False)); o.to_csv('tables/db_breaks.csv',index=False); J.to_parquet('cache/db_breaks_players.parquet')
