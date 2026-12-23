"""Weekly use: does the Combine Bend Score help early in a rookie season, on top of the games already played?"""
from common import *
rt=['lined_up_position','route_ran','team_coverage_man_zone','team_coverage_type','receiver_alignment','down','yards_to_go','cushion','coverage_assignment']
g=pl.concat([pl.read_parquet(f'cache/game_plays_{y}.parquet',columns=['nfl_id','game_id','play_id','n','lat95']) for y in(2023,2024,2025)]).to_pandas(); L=[]
for p in('WR','TE','DB'):
    d=load(rt,[p],(pl.col('coverage_assignment').is_not_null()) if p=='DB' else (pl.col('route_ran').is_not_null()&(pl.col('route_ran')!='SCREEN'))).merge(g,on=['nfl_id','game_id','play_id']).dropna(subset=['lat95'])
    cx=[c for c in rt if d[c].notna().any()]+['season','n']; d['r']=resid(d,'lat95',cx); L.append(d[['nfl_id','game_id','season','week','combine_position','r']])
d=pd.concat(L).merge(T[['nfl_id','draft_year']],on='nfl_id'); d=d[d.season==d.draft_year]; d['g']=d.groupby('nfl_id').week.rank(method='dense').astype(int)
y=d[d.g>4].groupby('nfl_id').r.agg(['mean','size']); y=y[y['size']>=40]; B=T.merge(y,left_on='nfl_id',right_index=True).merge(pd.read_parquet('cache/cornering.parquet')[['nfl_id','corner_best']],on='nfl_id').dropna(subset=['corner_best']).reset_index(drop=True)
G=(0,1,2,3,4)
for k in G: a=d[(d.g<=k)].groupby('nfl_id').r.agg(['mean','size']); B[f'm{k}']=B.nfl_id.map(a['mean']).fillna(0.); B[f'n{k}']=B.nfl_id.map(a['size']).fillna(0.)
v=d.groupby('nfl_id').r.var().median(); yr=B.draft_year.to_numpy(); pos=B.combine_position.to_numpy(); Y=B['mean'].to_numpy(); D=pd.get_dummies(B.combine_position).to_numpy(float)
def fore(b,k,mode):  # held-out-class forecasts; mode: 'game', 'both', 'combine', 'none'
    out=np.zeros(len(B))
    for u in(2023,2024,2025):
        tr=yr!=u; t2=max(np.mean([(Y[tr&(pos==p)]).var(ddof=1) for p in('WR','TE','DB')])-v*np.mean(1/B['size'][tr]),.002)  # spread between players, training classes only
        w=(B[f'n{k}']/(B[f'n{k}']+v/t2)).to_numpy(); m_,n_=B[f'm{k}'].to_numpy(),B[f'n{k}'].to_numpy(); av={p:np.average(m_[tr&(pos==p)],weights=n_[tr&(pos==p)]+1e-9) for p in('WR','TE','DB')}; mm=np.array([av[p] for p in pos]); X=[D]
        if mode in('game','both') and k>0: X.append((w*(m_-mm))[:,None])
        if mode=='both': X.append(((1-w)*b)[:,None])
        if mode=='combine': X.append(b[:,None])
        X=np.column_stack(X); out[~tr]=X[~tr]@np.linalg.lstsq(X[tr],Y[tr],rcond=None)[0]
    return out
bz=B.groupby('combine_position').corner_best.transform(lambda s:(s-s.mean())/s.std()).to_numpy(); mu=np.array([Y[pos==p].mean() for p in pos]); r2=lambda f,i:1-((Y[i]-f[i])**2).sum()/((Y[i]-mu[i])**2).sum(); al=np.arange(len(B)); rng=np.random.default_rng(0)
F={(m,k):fore(bz,k,m) for k in G for m in('game','both','combine')}; gain=lambda i,ks=(1,2,3,4):np.mean([r2(F['both',k],i)-r2(F['game',k],i) for k in ks]); I=[rng.integers(0,len(B),len(B)) for _ in range(3000)]
print('players',len(B),B.groupby(['combine_position','draft_year']).size().to_dict(),'median snaps per game',round(d[d.nfl_id.isin(B.nfl_id)].groupby(['nfl_id','g']).size().median())); O=[]
for k in G: b=[gain(i,(k,)) for i in I]; O.append(dict(games=k,median_snaps=B[f'n{k}'].median(),game_only=r2(F['game',k],al),combine_only=r2(F['combine',k],al),both=r2(F['both',k],al),gain=gain(al,(k,)),lo=np.quantile(b,.025),hi=np.quantile(b,.975),corr_early_late=part(B,f'm{k}','mean')['r'] if k else np.nan))
O=pd.DataFrame(O).round(3); print(O.to_string(index=False)); O.to_csv('tables/weekly_forecast.csv',index=False)
b=[gain(i) for i in I]; cl={u:round(gain(al[yr==u]),3) for u in(2023,2024,2025)}; key=B.combine_position+B.draft_year.astype(str); real=gain(al); sh=[]; F0=dict(F)
for _ in range(400):
    z=pd.Series(bz).groupby(key.to_numpy()).transform(lambda s:rng.permutation(s.to_numpy())).to_numpy(); sh.append(np.mean([r2(fore(z,k,'both'),al)-r2(F0['game',k],al) for k in(1,2,3,4)]))
pv=(np.sum(np.array(sh)>=real)+1)/(len(sh)+1); lo,hi=np.quantile(b,[.025,.975]); verdict='PASS' if lo>0 else 'PARTIAL' if min(cl.values())>0 and pv<.05 else 'FAIL'
print('PRIMARY gain',round(real,3),(round(lo,3),round(hi,3)),'by class',cl,'shuffle p',round(pv,3),verdict); grp=[]
for l,i in(('WR/TE',al[pos!='DB']),('DB',al[pos=='DB'])): q=[gain(rng.choice(i,len(i))) for _ in range(1500)]; grp.append((l,len(i),gain(i),*np.quantile(q,[.025,.975]),gain(i,(0,)))); print(l,len(i),np.round(grp[-1][2:],3))
pd.DataFrame([dict(group='All',n=len(B),gain=real,lo=lo,hi=hi,before_game_1=gain(al,(0,)),shuffle_p=pv,verdict=verdict,**{f'class_{u}':c for u,c in cl.items()})]+[dict(group=l,n=n,gain=a,lo=b_,hi=c,before_game_1=e) for l,n,a,b_,c,e in grp]).round(3).to_csv('tables/weekly_primary.csv',index=False)
# how fast do a rookie's own games overtake the Combine score? (secondary, no pass mark)
H=[]
for k in(1,2,3,4):
    f=lambda i:r2(F['game',k],i)-r2(F['combine',k],i); q=[f(i) for i in I]; h=[r2(F['game',k],i) for i in I]; H.append(dict(games=k,game_only=r2(F['game',k],al),g_lo=np.quantile(h,.025),g_hi=np.quantile(h,.975),lead_over_combine=f(al),lo=np.quantile(q,.025),hi=np.quantile(q,.975),classes_ahead=sum(f(al[yr==u])>0 for u in(2023,2024,2025))))
H=pd.DataFrame(H).round(3); print(H.to_string(index=False)); H.to_csv('tables/weekly_handover.csv',index=False)
B.assign(bz=bz).to_parquet('cache/weekly.parquet'); d.to_parquet('cache/weekly_plays.parquet')
