from common import *
RM={'GAUNTLET_DRILL':None,'SLANT_ROUTE_LEFT':'SLANT','CURL_ROUTE_RIGHT':'HITCH','HOOK_ROUTE_RIGHT':'HITCH','DAGGER_ROUTE_LEFT':'IN','IN_ROUTE_LEFT':'IN','SPEED_OUT_ROUTE_LEFT':'OUT','SPEED_OUT_LEFT':'OUT','GO_ROUTE_RIGHT':'GO','POST_CORNER_ROUTE_RIGHT':'CORNER','POST_CORNER_ROUTE_LEFT':'CORNER','CORNER_ROUTE':'CORNER','FLAT_ROUTE_LEFT':'FLAT'}
V=['lat95','vmax']; e=pd.read_parquet('cache/combine_events.parquet').merge(T[BASE],on=['nfl_id','draft_year']); e=e[e.combine_position.isin(['WR','TE'])]; e['route']=e.drill_name.map(RM); e=e.dropna(subset=['route'])
for v in V: e[v]=e.groupby(['drill_name','draft_year','combine_position'])[v].transform(lambda s:((s-s.mean())/s.std()).clip(-3.5,3.5) if len(s)>=8 else np.nan)
dr=e.groupby(['nfl_id','route'])[V].mean()
d=load(['route_ran','lined_up_position','team_coverage_man_zone','team_coverage_type','down','yards_to_go','cushion','separation_at_pass_forward'],['WR','TE'],pl.col('route_ran').is_in(sorted(set(dr.index.get_level_values(1)))))
gp=pd.concat([pd.read_parquet(f'cache/game_plays_{y}.parquet',columns=['nfl_id','game_id','play_id','n']+V) for y in(2023,2024,2025)]); d=d.merge(gp,on=['nfl_id','game_id','play_id'])
cx=['route_ran','lined_up_position','team_coverage_man_zone','team_coverage_type','down','yards_to_go','cushion','season','n','combine_position']
for v in V: d[v]=resid(d,v,cx)
s=d.dropna(subset=['separation_at_pass_forward']).copy(); s['sep']=resid(s,'separation_at_pass_forward',cx)
g=d.groupby(['nfl_id','route_ran'])[V].mean().join(d.groupby(['nfl_id','route_ran']).size().rename('k')).join(s.groupby(['nfl_id','route_ran']).sep.mean()); g=g[g.k>=15]
B=T.set_index('nfl_id'); 
def adj(M):  # adjust each player x route column for size + class + position
    o={}
    for c in M.columns:
        x=M[c].dropna(); 
        if len(x)<15: continue
        b=B.loc[x.index]; q=b.combine_position+b.draft_year.astype(str); Z=np.column_stack([np.ones(len(x)),b.combine_weight.rank(),b.combine_height.rank()]+[(q==u)*1. for u in sorted(q.unique())[1:]]); y=stats.norm.ppf((x.rank()-.5)/len(x)); r=y-Z@np.linalg.lstsq(Z,y,rcond=None)[0]; o[c]=pd.Series(r/r.std(),index=x.index)
    return pd.DataFrame(o)
rng=np.random.default_rng(0); out=[]; mats={}
for v in V+['sep']:
    for a in(V if v=='sep' else [v]):
        D=adj(dr[a].unstack()); G=adj(g[v].unstack()); C=[c for c in G if c in D]; ids=sorted(set(D.index)&set(G.index)); D=D.loc[ids,C].to_numpy(); G=G.loc[ids,C].to_numpy()
        def st(D):
            M=np.full((len(C),len(C)),np.nan); num=np.zeros((2,2))
            for i in range(len(C)):
                for j in range(len(C)):
                    p=D[:,i]*G[:,j]; ok=~np.isnan(p); M[i,j]=p[ok].mean() if ok.sum()>=15 else np.nan; w=int(i==j); num[w]+=[p[ok].sum(),ok.sum()]
            return M,num[1,0]/num[1,1],num[0,0]/num[0,1]
        M,same,other=st(D); nl=np.array([st(D[rng.permutation(len(ids))])[1:] for _ in range(600)]); mats[a+'>'+v]=pd.DataFrame(M,C,C)
        out.append(dict(drill=a,game=v,players=len(ids),pairs=int((~np.isnan(D*G)).sum()),same=same,other=other,p_same=(np.abs(nl[:,0])>=abs(same)).mean(),p_diff=((nl[:,0]-nl[:,1])>=same-other).mean()))
o=pd.DataFrame(out).round(4); print(o.to_string(index=False)); o.to_csv('tables/same_route.csv',index=False)
for v in V: mats[v+'>'+v].to_csv(f'tables/same_route_matrix_{v}.csv'); print(v,'rows=drill, cols=NFL route\n',mats[v+'>'+v].round(2).to_string())
for v in V: print('repeatability of route-level game',v,{r:round(split(d[d.route_ran==r],v,10)[0],2) for r in sorted(d.route_ran.unique())})
