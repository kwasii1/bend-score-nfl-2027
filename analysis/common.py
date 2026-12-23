import pandas as pd, numpy as np, polars as pl
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor as HG
from sklearn.model_selection import GroupKFold, cross_val_predict
T=pd.read_parquet('cache/player_table.parquet')
BASE=['nfl_id','combine_position','draft_year','combine_weight','combine_height','log_pick']
sb=lambda r:2*r/(1+r)
def thirds(s): r=(s.rank(method='first').astype(int)-1)*3; n=len(s)-1; return (r>n).astype(int)+(r>2*n).astype(int)  # low/middle/high by rank, in whole numbers, so no rounding moves a borderline player
def load(cols,pos,filt):
    G=pl.read_parquet('cache/games.parquet').filter(pl.col('season_type')=='REG').select('game_id','week','season')
    return pl.read_parquet('cache/player_play.parquet',columns=list(dict.fromkeys(['game_id','play_id','nfl_id','play_nullified_by_penalty']+cols))).with_row_index('row_').filter(filt&(pl.col('play_nullified_by_penalty')=='N')).join(G,on='game_id').join(pl.from_pandas(T[['nfl_id','combine_position']]).filter(pl.col('combine_position').is_in(pos)),on='nfl_id').sort('row_').drop('row_').to_pandas()  # file order: joins do not promise one, and the model's early stopping depends on it
def resid(d,y,cx):
    X=d[cx].copy(); cat=[]
    for i,c in enumerate(cx):
        if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype==bool: X[c]=pd.Categorical(X[c]).codes.astype(float); X.loc[X[c]<0,c]=np.nan; cat.append(i)
    m=HG(max_iter=100,learning_rate=.08,min_samples_leaf=80,categorical_features=cat,random_state=0); return d[y].to_numpy(float)-cross_val_predict(m,X.to_numpy(float),d[y].to_numpy(float),groups=d.nfl_id,cv=GroupKFold(4))
def part(d,x,y,ctl=('combine_weight','combine_height'),seed=0,B=1000):
    d=d[list(dict.fromkeys([x,y,'combine_position','draft_year',*ctl]))].dropna(); n=len(d); g=d.combine_position+d.draft_year.astype(str)
    Z=np.column_stack([np.ones(n)]+[stats.rankdata(d[c]) for c in ctl]+[(g==u)*1. for u in sorted(g.unique())[1:]]); k=np.linalg.matrix_rank(Z)
    e=[(lambda v:v-Z@np.linalg.lstsq(Z,v,rcond=None)[0])(d.groupby('combine_position')[c].rank(pct=True).to_numpy()) for c in(x,y)]; r=np.corrcoef(*e)[0,1]
    i=np.random.default_rng(seed).integers(0,n,(B,n)); b=[np.corrcoef(e[0][j],e[1][j])[0,1] for j in i]
    return dict(x=x,y=y,n=n,r=r,lo=np.quantile(b,.025),hi=np.quantile(b,.975),p=2*stats.t.sf(abs(r)*np.sqrt((n-k-1)/(1-r*r)),n-k-1))
def split(d,v,mn):  # odd/even week reliability
    h=d.assign(h=d.week%2).groupby(['nfl_id','h'])[v].agg(['mean','size']); h=h[h['size']>=mn]['mean'].unstack().dropna(); return sb(h[0].corr(h[1])),len(h)
