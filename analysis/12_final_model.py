from common import *
from scipy.optimize import minimize
# --- A. are early-sprint measures noisy for skill players once the recording start is ignored? ---
A=pd.read_parquet('cache/forty_robust.parquet').merge(T[['nfl_id','combine_position']],on='nfl_id').sort_values('event_id'); o=[]
for p in('WR','DB','TE','OL','DL'):
    g=A[A.combine_position==p].groupby('nfl_id')
    for c in('f40_t0_10','t_2to6','t_3to7','t_x12_20','peak_power','f40_Pkg'): s=g[c].agg(['first','last','size']); s=s[s['size']>1]; o.append((c,p,sb(s['first'].corr(s['last']))))
o=pd.DataFrame(o,columns=['m','pos','rel']).pivot(index='m',columns='pos',values='rel')[['WR','DB','TE','OL','DL']].round(2); print('run1 vs run2 repeatability\n',o); o.to_csv('tables/early_sprint_reliability.csv')
sk=T[T.combine_position.isin(['WR','DB','TE'])].merge(A.groupby('nfl_id')[['t_2to6','t_3to7','peak_power']].mean(),left_on='nfl_id',right_index=True)
for x in('t_2to6','t_3to7','peak_power','f40_Pkg'):
    for y in('g_vmax','g_burst1s','g_acc95'): q=part(sk,x,y,B=50); print('skill',x,y,q['n'],round(q['r'],2),round(q['p'],3),end=' | ')
print()
# --- B. one model for all like-for-like tests: trait x group effect + position deviation, correlated errors from bootstrap ---
C=pd.read_parquet('cache/cornering.parquet')[['nfl_id','corner_best']]; D=T.merge(C,on='nfl_id',how='left'); D['line']=D.combine_position.isin(['OL','DL'])
PR=[('Top speed (40)','f40_vmax','g_vmax'),('Cornering','corner_best','g_lat95'),('Top speed (drills)','sk_vmax','g_vmax'),('First-second burst','sk_burst1s','g_burst1s'),('Acceleration','sk_acc95','g_acc95'),('Braking','sk_dec95','g_dec95'),('Cut: entry speed','sk_cut_entry','g_cut_entry'),('Cut: speed kept','sk_cut_keep','g_cut_keep'),('Cut: braking','sk_cut_brake','g_cut_brake'),('Cut: re-acceleration','sk_cut_reaccel','g_cut_reaccel')]
# line cornering uses the same turning-drill idea only where available; fall back to sk_lat95
D.loc[D.line,'corner_best']=D.loc[D.line,'sk_lat95']
def zs(d,idx=None):
    out=[]
    for _,x,y in PR:
        q=d[[x,y,'combine_weight','combine_height','draft_year']] if idx is None else d.iloc[idx][[x,y,'combine_weight','combine_height','draft_year']]; q=q.dropna(); n=len(q)
        Z=np.column_stack([np.ones(n),stats.rankdata(q.combine_weight),stats.rankdata(q.combine_height)]+[(q.draft_year==u)*1. for u in sorted(q.draft_year.unique())[1:]]); H=lambda v:v-Z@np.linalg.lstsq(Z,v,rcond=None)[0]; out.append(np.arctanh(np.corrcoef(H(stats.rankdata(q[x])),H(stats.rankdata(q[y])))[0,1]))
    return np.array(out)
rng=np.random.default_rng(0); yv=[];S=[];lab=[]
for p in('WR','DB','TE','OL','DL'):
    d=D[(D.combine_position==p)&D.g_vmax.notna()].reset_index(drop=True); yv.append(zs(d)); b=np.array([zs(d,rng.integers(0,len(d),len(d))) for _ in range(300)]); c=np.corrcoef(b.T)
    n=np.array([d[[x,y]].dropna().shape[0] for _,x,y in PR]); se=1/np.sqrt(n-7); S.append(c*np.outer(se,se)); lab+=[(t[0],p) for t in PR]
y=np.concatenate(yv); V=np.zeros((50,50)); 
for i in range(5): V[i*10:i*10+10,i*10:i*10+10]=S[i]
grp=[('line' if p in('OL','DL') else 'skill') for _,p in lab]; keys=sorted(set((t,g) for (t,_),g in zip(lab,grp))); Zt=np.array([[1.*(k==(t,g)) for k in keys] for (t,_),g in zip(lab,grp)]); one=np.ones(50)
def nll(th): t,w=np.exp(th); K=V+t**2*Zt@Zt.T+w**2*np.eye(50); L=np.linalg.slogdet(K)[1]; Ki=np.linalg.inv(K); m=one@Ki@y/(one@Ki@one); return .5*(L+(y-m)@Ki@(y-m)+np.log(one@Ki@one))
# integrate over a grid of variance terms (half-normal(0.25) priors) instead of trusting one estimate
gr=np.array([.01,.03,.06,.09,.12,.16,.2,.25,.3,.4]); W=[];Mu=[];Va=[]
for t in gr:
    for w in gr:
        K=V+t**2*Zt@Zt.T+w**2*np.eye(50); Ki=np.linalg.inv(K); s0=one@Ki@one; m=one@Ki@y/s0; W.append(-nll(np.log([t,w]))-(t**2+w**2)/(2*.25**2)); G=t**2*Zt.T@Ki; a=1-G@one; Mu.append(m+G@(y-m)); Va.append(np.diag(t**2*np.eye(len(keys))-G@Zt*t**2)+a**2/s0)
W=np.exp(np.array(W)-max(W)); W/=W.sum(); Mu=np.array(Mu); Va=np.array(Va); mu=W@Mu; draws=np.concatenate([rng.normal(Mu[i],np.sqrt(Va[i]),(int(round(W[i]*20000)),len(keys))) for i in range(len(W)) if round(W[i]*20000)>0])
F=pd.DataFrame(dict(trait=[k[0] for k in keys],group=[k[1] for k in keys],r=np.tanh(np.median(draws,0)),lo=np.tanh(np.quantile(draws,.025,0)),hi=np.tanh(np.quantile(draws,.975,0)),p_pos=(draws>0).mean(0),p_gt_01=(draws>np.arctanh(.1)).mean(0))).sort_values('r',ascending=False).round(3); print(F.to_string(index=False)); F.to_csv('tables/final_transfer_model.csv',index=False)
# --- C. winner's-curse shrinkage for interior power: prior = spread of all interior tests ---
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('10_pass_rush.py',encoding='utf8').read())
feats=[c for c in P if c.startswith(('sk_','f40_')) and c not in('sk_n',)]+['ten_yd_split','forty','vertical','broad_jump','arm_length','ngs_athleticism_score']; zz=[]
feats=[c for c in feats if c not in('f40_Pabs','f40_F0','f40_tau','f40_t0_10')]  # near-copies of power: count that family once
for f_ in feats:
    q=reg(f_,'press',grp='interior')[0]
    if q['n']>=18: zz.append((np.arctanh(q['r']),1/np.sqrt(q['n']-8),f_))
z=np.array([a[0] for a in zz]); se=np.array([a[1] for a in zz]); t2=max((z**2-se**2).mean(),.0); i=[a[2] for a in zz].index('f40_Pkg'); k=t2/(t2+se[i]**2); po=k*z[i]; ps=np.sqrt(k)*se[i]; print('interior power: raw r',round(np.tanh(z[i]),2),'shrunk',round(np.tanh(po),2),'95%',np.round(np.tanh([po-1.96*ps,po+1.96*ps]),2),'prior sd',round(np.sqrt(t2),2)); pd.DataFrame([dict(raw=np.tanh(z[i]),shrunk=np.tanh(po),lo=np.tanh(po-1.96*ps),hi=np.tanh(po+1.96*ps))]).to_csv('tables/power_shrunk.csv',index=False)
