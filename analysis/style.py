import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap as L
INK,INK2,GRID='#191919','#666666','#e6e6e6'
BLUE,ORANGE,AQUA,YELLOW,MAGENTA='#257de0','#f47230','#00b894','#f2a600','#ee7fac'
GRAY='#b8b8b8'
SEQ=L.from_list('seq',['#f4f8fe','#cce3fd','#84b9f3','#338ced','#1b64be','#0e3d7e'])
DIV=L.from_list('div',['#a82a2c','#ec4647','#f6b0b0','#efefef','#9dc8f7','#257de0','#0e3d7e'])
mpl.rcParams.update({'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','font.family':'sans-serif','font.sans-serif':['Segoe UI','DejaVu Sans'],'font.size':10,'text.color':INK,'axes.labelcolor':INK2,'xtick.color':INK2,'ytick.color':INK2,'axes.edgecolor':GRID,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':False,'grid.color':GRID,'grid.linewidth':.8,'axes.axisbelow':True,'axes.titlesize':11,'axes.titlelocation':'left','axes.titleweight':'bold','xtick.major.size':0,'ytick.major.size':0,'figure.dpi':110})
def title(fig,t,s,y=1.0):
    fig.suptitle(t,x=.01,y=y+.055,ha='left',fontsize=14,fontweight='bold'); fig.text(.01,y,s,ha='left',va='top',fontsize=10,color=INK2)
def save(fig,n): fig.savefig(f'figures/{n}.png',dpi=140,bbox_inches='tight')
def heat(ax,M,cmap,vmin,vmax,fmt='{:.2f}',mask=None):
    im=ax.imshow(M.values.astype(float),cmap=cmap,vmin=vmin,vmax=vmax,aspect='auto')
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v=M.values[i,j]
            if v==v:
                q=(v-vmin)/(vmax-vmin); dark=(q>.6) if cmap is SEQ else (q>.82 or q<.18)
                ax.text(j,i,fmt.format(v),ha='center',va='center',fontsize=8.5,color='white' if dark else INK)
    ax.set_xticks(range(M.shape[1]),M.columns); ax.set_yticks(range(M.shape[0]),M.index)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xticks([x-.5 for x in range(1,M.shape[1])],minor=True); ax.set_yticks([x-.5 for x in range(1,M.shape[0])],minor=True); ax.grid(which='minor',color='white',lw=2); ax.tick_params(which='minor',length=0)
    return im
