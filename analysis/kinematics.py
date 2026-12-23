"""Shared movement definitions, applied IDENTICALLY to combine drills and NFL snaps.
Velocity comes from (s, dir), lightly smoothed (3 frames). `dis` is never used: in the
combine file it is squared distance. dt = 0.1 s."""
import polars as pl
H=4            # half window (frames) for measuring a turn: +-0.4 s
CUT_DEG=45     # minimum heading change to count as a cut
def add_kin(df,k):
    """df sorted by k+[ts]; k = list of keys that define one attempt/play."""
    r=pl.col('dir').radians()
    df=df.with_columns(vx=pl.col('s')*r.sin(),vy=pl.col('s')*r.cos())
    df=df.with_columns([pl.col(c).rolling_mean(3,center=True,min_samples=1).over(k) for c in('vx','vy')])
    df=df.with_columns(v=(pl.col('vx')**2+pl.col('vy')**2).sqrt())
    n=lambda c,j: pl.col(c).shift(j).over(k)
    df=df.with_columns(at=((n('v',-1)-n('v',1))/.2),
        cr=n('vx',1)*n('vy',-1)-n('vy',1)*n('vx',-1), dt_=n('vx',1)*n('vx',-1)+n('vy',1)*n('vy',-1),
        crH=n('vx',H)*n('vy',-H)-n('vy',H)*n('vx',-H), dtH=n('vx',H)*n('vx',-H)+n('vy',H)*n('vy',-H),
        vpre=n('v',H),vpost=n('v',-H))
    df=df.with_columns(al=pl.col('v')*pl.arctan2('cr','dt_').abs()/.2,
        turn=pl.when((pl.col('vpre')>1.5)&(pl.col('vpost')>1.5)).then(pl.arctan2('crH','dtH').abs().degrees()).otherwise(0).fill_null(0))
    df=df.with_columns(
        tmax=pl.col('turn').rolling_max(11,center=True,min_samples=1).over(k),
        entry=pl.col('v').rolling_max(11,min_samples=1).over(k),                       # max speed in previous 1.0 s
        exit=pl.col('v').reverse().rolling_max(11,min_samples=1).reverse().over(k),    # max speed in next 1.0 s
        vmin=pl.col('v').rolling_min(2*H+1,center=True,min_samples=1).over(k),
        dec=pl.col('at').rolling_min(11,min_samples=1).over(k),
        acc=pl.col('at').reverse().rolling_max(11,min_samples=1).reverse().over(k))
    return df.with_columns(cut=(pl.col('turn')>=CUT_DEG)&(pl.col('turn')==pl.col('tmax'))&(pl.col('entry')>=3))
C=pl.col('cut')
AGG=[pl.col('v').max().alias('vmax'),pl.col('at').quantile(.95).alias('acc95'),(-pl.col('at').quantile(.05)).alias('dec95'),
     pl.col('al').quantile(.95).alias('lat95'),pl.col('v').mean().alias('vmean'),
     (pl.col('v').head(10).sum()*.1).alias('burst1s'),
     C.sum().alias('n_cuts'),pl.col('turn').filter(C).mean().alias('cut_turn'),
     pl.col('entry').filter(C).mean().alias('cut_entry'),pl.col('exit').filter(C).mean().alias('cut_exit'),
     (pl.col('vmin')/pl.col('entry')).filter(C).mean().alias('cut_keep'),   # share of speed kept through the cut
     (-pl.col('dec')).filter(C).mean().alias('cut_brake'),pl.col('acc').filter(C).mean().alias('cut_reaccel')]
