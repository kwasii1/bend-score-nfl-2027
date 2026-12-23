"""Does the production link depend on single players? Reuses 09b definitions."""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('09b_production.py',encoding='utf8').read())
nm=T.set_index('nfl_id').display_name; P0=P.copy(); o=[]
for k in('r_yprr','r_target'):
    b=reg('corner_best',Y[k]); ids=P0.merge(Y[k],left_on='nfl_id',right_index=True).nfl_id
    for i in ids: P=P0[P0.nfl_id!=i]; q=reg('corner_best',Y[k]); o.append(dict(y=k,player=nm[i],r=q['r'],p=q['p'],beta=q['beta'],shift=q['r']-b['r']))
    P=P0; print(k,'all players r=%.3f p=%.3f'%(b['r'],b['p']))
    x=pd.DataFrame([a for a in o if a['y']==k]).sort_values('shift'); print(x.head(4).round(3).to_string(index=False)); print(x.tail(2).round(3).to_string(index=False))
    # rank-based version: single players cannot dominate
    J=P0.merge(Y[k],left_on='nfl_id',right_index=True); print('rank-based',{a:(round(v,3) if not isinstance(v,str) else v) for a,v in part(J,'corner_best','y').items()}); JN=J[J.display_name!='Puka Nacua']; print('rank-based, no Nacua',{a:(round(v,3) if not isinstance(v,str) else v) for a,v in part(JN,'corner_best','y').items()})
pd.DataFrame(o).to_csv('tables/production_influence.csv',index=False)
# does the drill -> game transfer survive the same check?
C=pd.read_parquet('cache/cornering.parquet')[['nfl_id','corner_best','corner_orig']]; s=T[T.combine_position.isin(['WR','DB','TE'])].merge(C,on='nfl_id').dropna(subset=['g_lat95'])
L=[(part(s[s.nfl_id!=i],'corner_best','g_lat95',B=2)['r'],nm[i]) for i in s.nfl_id]; print('transfer: base %.3f, leave-one-out range'%part(s,'corner_best','g_lat95',B=2)['r'],min(L),max(L))
for yr in(2023,2024,2025): print('transfer',yr,{a:(round(v,3) if not isinstance(v,str) else v) for a,v in part(s[s.draft_year==yr],'corner_best','g_lat95').items()})
J=P0.merge(Y['r_yprr'].rename(columns={'y':'yprr_oe'})[['yprr_oe']],left_on='nfl_id',right_index=True).merge(Y['r_target'].rename(columns={'y':'tgt_oe'})[['tgt_oe']],left_on='nfl_id',right_index=True); J[['display_name','combine_position','draft_year','corner_best','yprr_oe','tgt_oe']].to_csv('tables/production_players.csv',index=False)
