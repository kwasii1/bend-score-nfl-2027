"""Is interior 'power' real or an artefact of where each 40-yard recording starts?"""
import io, contextlib
with contextlib.redirect_stdout(io.StringIO()): exec(open('10_pass_rush.py',encoding='utf8').read())
f=pl.read_parquet('cache/combine_tracking.parquet').filter((pl.col('drill_type')=='FORTY_YARD_DASH')&(pl.col('entity_type')=='PLAYER')).sort('event_id','time'); rows=[]
for (e,i),g in f.group_by(['event_id','nfl_id'],maintain_order=True):
    s=g['s'].to_numpy(); a_=g['a'].to_numpy(); x=g['x'].to_numpy(); t=np.arange(len(s))*.1
    if len(s)<40 or s.max()<7: continue
    k=np.argmax(s); cr=lambda v:np.interp(v,s[:k+1],t[:k+1]); xc=lambda v:np.interp(v,x,t); d=np.gradient(s,.1)
    pk=(s*d)[:k+1]*.9144**2
    rows.append(dict(nfl_id=i,event_id=e,s0=s[0],x0=x[0],peak_power=pk.max(),peak_power3=np.convolve(pk,np.ones(3)/3,'valid').max(),t_3to7=cr(7)-cr(3),t_2to6=cr(6)-cr(2),peak_acc=d.max(),t_x12_20=xc(20)-xc(12),t_to_x20=xc(20),v_at_1s_after3=np.interp(cr(3)+1,t,s)))
A=pd.DataFrame(rows).merge(pd.read_parquet('cache/forty_events.parquet'),on=['nfl_id','event_id']); A.to_parquet('cache/forty_robust.parquet')
B=A.groupby('nfl_id').mean(numeric_only=True).drop(columns=['draft_year']).add_prefix('m_').reset_index(); Q=T[['nfl_id','combine_position','ten_yd_split','forty','combine_weight']].merge(B,on='nfl_id')
print('correlation with OFFICIAL 10-yd split, within position'); V=['m_f40_t0_10','m_t_x12_20','m_t_to_x20','m_t_3to7','m_t_2to6','m_peak_power','m_f40_Pkg','m_s0','m_x0']
print(Q.groupby('combine_position').apply(lambda d:d[V].corrwith(d.ten_yd_split,method='spearman')).round(2).to_string())
print('correlation with first-frame speed s0'); print(Q.groupby('combine_position').apply(lambda d:d[['m_f40_Pkg','m_f40_tau','m_f40_t0_10','m_f40_F0','m_peak_power','m_t_3to7','m_t_2to6','m_t_x12_20']].corrwith(d.m_s0,method='spearman')).round(2).to_string())
print('spread',A[['s0','x0']].describe().round(2).to_string()); 
r=A.sort_values('event_id').groupby('nfl_id').agg(['first','last','size'])
P=P.merge(B,on='nfl_id',how='left'); O=[]
for x in('m_f40_Pkg','m_s0','m_peak_power','m_peak_power3','m_peak_acc','m_t_3to7','m_t_2to6','m_t_x12_20','m_v_at_1s_after3','m_f40_t0_10'):
    q=reg(x,'press',grp='interior')[0]; c=reg(x,'press',ctl=['ten_yd_split'],grp='interior')[0]; w=r[x[2:]]; w=w[w['size']>1]; w=w[w.index.isin(dl.nfl_id)]; O.append(dict(measure=x[2:],n=q['n'],r=q['r'],p=q['p'],r_given_10yd=c['r'],p_given_10yd=c['p'],retest=w['first'].corr(w['last'])))
q=reg('m_f40_Pkg','press',ctl=['m_s0'],grp='interior')[0]; O.append(dict(measure='f40_Pkg | s0 controlled',n=q['n'],r=q['r'],p=q['p']))
q=reg('m_s0','press',ctl=['m_f40_Pkg'],grp='interior')[0]; O.append(dict(measure='s0 | power controlled',n=q['n'],r=q['r'],p=q['p']))
O=pd.DataFrame(O).round(3); print(O.to_string(index=False)); O.to_csv('tables/power_trim_checks.csv',index=False)
i_=P[(P.grp=='interior')].merge(Y['press'],left_on='nfl_id',right_index=True); print('interior corr matrix\n',i_[['m_f40_Pkg','m_s0','m_peak_power','m_t_3to7','m_t_x12_20','ten_yd_split','y']].corr('spearman').round(2).to_string())
