"""Generate sixteen C5 figures and three separate historical controls at 180 mm width."""
from functools import partial
import math

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator, ScalarFormatter
import numpy as np

INK, MUTED, GRID = "#191B1F", "#42474D", "#C3C8CF"
PME, ESP, ALT = "#565D66", "#105F9F", "#B9501B"
METHODS = (("PME", PME, "o"), ("ESP", ESP, "s"))
HIPPO = ("H-21k", "H-171k", "H-1375k-periodic-clone")
STYLE = {
    "font.size": 7, "axes.labelsize": 8, "axes.labelpad": 3,
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "pdf.fonttype": 42, "svg.fonttype": "none", "legend.frameon": False,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
    "xtick.major.size": 2.45, "ytick.major.size": 2.45,
    "xtick.major.width": .65, "ytick.major.width": .65,
    "xtick.labelsize": 7.0, "ytick.labelsize": 7.0, "legend.fontsize": 7.1,
    "text.color": INK, "axes.edgecolor": "#2F3438", "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "axes.linewidth": .7,
    "xtick.minor.visible": False, "ytick.minor.visible": False,
    "xtick.major.pad": 2.5, "ytick.major.pad": 2.5, "mathtext.default": "regular",
    "axes.axisbelow": True, "legend.borderaxespad": 0, "legend.borderpad": 0,
    "legend.columnspacing": 1.6, "legend.handletextpad": .55,
}


def canvas(height):
    return plt.figure(figsize=(180/25.4, height/25.4))


def panel(fig, letter, title, x, top, width, height, indent=15):
    h = fig.get_figheight()*25.4
    ax = fig.add_axes([x/180, 1-(top+height)/h, width/180, height/h])
    common = dict(transform=ax.transAxes, va="baseline", clip_on=False)
    ax.text(-indent/width, 1+4.35/height, letter, fontsize=8.9, weight="bold", **common)
    ax.text((5.0-indent)/width, 1+4.35/height, title, fontsize=8.0, **common)
    return ax


def guides(ax, axis="y", value=0):
    line = ax.axhline if axis == "y" else ax.axvline
    line(value, color="#63676D", ls=(0, (3.6, 2.5)), lw=.7, zorder=1.2)


def key(fig, handles, y=4.2):
    fig.legend(handles=handles, loc="center",
               bbox_to_anchor=(.5, 1-y/(fig.get_figheight()*25.4)),
               ncol=len(handles), handlelength=2.1)


def method_key(fig, lines=False, y=4.2):
    key(fig, [Line2D([], [], color=c, label=m, ls="-" if lines else "none",
                     marker=mk, ms=5, lw=1.13, markerfacecolor="white" if m=="PME" else c)
              for m, c, mk in METHODS], y=y)



from audit_c5 import scan_choices,matched_results,fft_decomposition,comparison
from audit_c5 import A,H,R,DIR,SETS,MET,err,cost,sub,read,profiles,near,window,sweep,energy,diff_stats
from pathlib import Path
import csv, argparse
mpl.rcParams.update(STYLE)
mpl.rcParams["svg.hashsalt"]="esp-pol-c5"
TEAL='#007D69'
models=[('AMOEBA',ESP,'s'),('HIPPO',ALT,'^')]
def label(ax,x,y,t,c=INK,dx=0,dy=0,ha='center',size=8.0):
    ax.annotate(t,(x,y),xytext=(dx,dy),textcoords='offset points',color=c,
                fontsize=size,ha=ha,va='center',clip_on=False)
def legend(ax,loc='upper left',cols=1):
    ax.legend(loc=loc,ncol=cols,borderaxespad=.45,labelspacing=.52,handlelength=1.7)
def four(titles,top=10,ht=37,gap=22,x=19,w=67):
    fig=canvas(top+2*ht+gap+14)
    return fig,[panel(fig,le,title,x+i%2*88,top+i//2*(ht+gap),w,ht,x-3)
                for i,(le,title) in enumerate(zip('abcd',titles))]
def geometry():
    _,s,bins=next(profiles())
    x=np.linspace(0,1,501)
    phase=(np.arange(1800)+.5)/1800
    t=(phase[:,None]+1.5-np.arange(5)).ravel()
    order=np.argsort(t)
    vals=[np.stack([window(s,bins,u,key) for u in phase]).ravel()[order] for key in ('spread','d1')]
    return x,[near(s,x,m) for m in [0,1,3,5]],t[order],vals
def sample_weights():
    _,profile,bins=next(profiles())
    return .31+1.5-np.arange(5), window(profile,bins,.31,'spread')
def window_four():
    from assignment_check import basis
    phase=(np.arange(450)+.5)/450
    t=(phase[:,None]+1-np.arange(4)).ravel()
    v=basis(phase,'weighted').reshape(-1,4)
    ix=np.argsort(t)
    return t[ix],v[ix,0],v[ix,1]
def tap_sets():
    from assignment_check import basis
    _,profile,bins=next(profiles())
    phase=.31
    # Identical fractional coordinate in both paths, with the two
    # lane origins used in the particle calculation.
    return [(5,phase+1.5-np.arange(5),window(profile,bins,phase,'spread')),
            (4,phase+1-np.arange(4),basis(np.array([phase]),'weighted')[0,:,0])]
def site_origins():
    (_,z5,_),(_,z4,_) = tap_sets()
    # At phase 0.31, adding 1/2 does not change the integer cell index.
    assert np.allclose(z4+.5,z5[:4])
    return [(5,0.,z5),(4,0.,z4),(4,.5,z4+.5)]
def split():
    fig=canvas(127)
    a,b,c=[panel(fig,l,title,16+60*i,11,41,34,14)
        for i,(l,title) in enumerate(zip('abc',['Coulomb split','Radial force coefficients','Four- and five-point grids']))]
    edge=panel(fig,'d','Fifth order at the cutoff',16,73,41,38,14)
    tail=panel(fig,'e','High-frequency power',76,73,41,38,14)
    finite=panel(fig,'f','Finite-band RMS estimate',136,73,41,38,14)
    x,(n,z1,z3,z5),t,(w,der)=geometry()
    for ax in (a,b):
        ax.set(xlim=(0,1),ylim=(-.025,1.10),xticks=[0,.5,1],yticks=[0,.5,1],
               xticklabels=['0','0.5','1'],yticklabels=['0','0.5','1'],xlabel=r'Distance, $r/r_c$')
    a.set_ylabel('Fraction of $1/r$')
    a.plot(x,n,color=ALT,lw=1.35)
    a.plot(x,1-n,color=ESP,lw=1.35,ls=(0,(4,1.6)))
    label(a,.74,.79,'Far',ESP)
    label(a,.74,.20,'Near',ALT)
    for y,col,ls in [(z1,PME,(0,(2,1.5))),(z3,ESP,(0,(5,1.5))),(z5,ALT,'-')]:
        b.plot(x,y,color=col,lw=1.4,ls=ls)
    b.set_ylabel('Near / bare coefficient')
    label(b,.19,.47,'m = 1',PME)
    label(b,.511,.565,'m = 3',ESP)
    label(b,.90,.983,'m = 5',ALT)
    from endpoint_test import bands,curves,experiment
    r,splits=curves()
    q,measures=bands()
    q,measures=q[2:],measures[:,2:]
    edge.set(xlim=(.94,1.018),ylim=(-.010,.245),xticks=[.94,.96,.98,1],xticklabels=['0.94','0.96','0.98','1'],
             yticks=[0,.05,.10,.15,.20],yticklabels=['0','0.05','0.1','0.15','0.2'],
             xlabel=r'Distance, $r/r_c$',ylabel='Near / bare, $m=5$')
    edge.axvline(1,ymax=.965,color=GRID,lw=.75)
    tail.set(xscale='log',yscale='log',xlim=(105,1850),ylim=(.0015,5500),xticks=q,
             xticklabels=[str(int(v)) for v in q],xlabel='Lower edge of band, $Q$',ylabel='Spectral power, $J(Q)$',
             yticks=[.01,1,100],yticklabels=['0.01','1','100'])
    tail.xaxis.set_minor_locator(NullLocator())
    tail.yaxis.set_minor_locator(NullLocator())
    styles=[(PME,'o',(0,(3.8,2))),(ESP,'^',(0,(1.5,1.5))),(ALT,'s','-')]
    for j,(clr,marker,style) in enumerate(styles):
        edge.plot(r,splits[j],color=clr,lw=1.36,ls=style,label='$C^'+str(j+3)+'$')
        edge.plot(1,splits[j,-1],marker,color=clr,mfc='white' if j!=2 else clr,mew=.9,ms=4)
        tail.plot(q,measures[j],color=clr,lw=1.22,ls=style,marker=marker,ms=4.15,mew=.95,mfc=clr if j==2 else 'white')
        label(edge,1.007,splits[j,-1]+.004,'$C^'+str(j+3)+'$',clr,ha='left',size=8.2)
        label(tail,1195,measures[j,-1],'$C^'+str(j+3)+'$',clr,ha='left')
    policies=experiment('orders')
    finite.set(xlim=(2.63,5.37),ylim=(6.25,10.74),xticks=[3,4,5],yticks=[7,8,9,10],
               xlabel='Matched derivatives',ylabel=r'All-pair proxy, $P_{\mathrm{all}}$ ($\times10^{-5}$)')
    for i,(name,cap) in enumerate([('initial','Initial window'),('selected','Selected window')]):
        values=[r['P_all']*1e5 for r in policies if r['window']==name]
        finite.plot([3,4,5],values,ls='-' if i else '--',color=MUTED,lw=1.05)
        for (clr,mk,ls),u,v in zip(styles,[3,4,5],values):
            finite.plot(u,v,mk,color=clr,mfc=clr if i else 'white',mew=.9,ms=4.4)
            label(finite,u,v,f'{v:.2f}',clr,dy=-9 if i else 9,size=7.7)
        label(finite,3.94,7.95 if i else 10.34,cap,MUTED,size=7.65)
    t4,w4,dw4=window_four()
    c.set(xlim=(-2.6,2.6),ylim=(-.04,1.40),yticks=[0,.2,.4,.6],
          yticklabels=['0','0.2','0.4','0.6'],xticks=[-2,-1,0,1,2],
          xlabel='Offset (mesh cells)',ylabel='Weight')
    c.yaxis.set_label_coords(-.226,.245)
    c.spines['left'].set_bounds(0,.68)
    c.plot(t,w,color=TEAL,lw=1.31)
    c.plot(t4,w4,color=ESP,lw=1.19,ls=(0,(3,1.6)))
    c.axhline(.755,color=GRID,lw=.65)
    for p,z,weights in tap_sets():
        clr,mk,fill=(TEAL,'^','white') if p==5 else (ESP,'s',ESP)
        c.plot(z,weights,color=clr,mfc=fill,ms=3.5,mew=.78,ls='none',marker=mk)
    for (p,delta,z),v,txt in zip(site_origins(),[1.29,1.085,.88],[r'$\delta_5$ = 0',r'$\delta_4$ = 0',r'$\delta_4$ = ½']):
        clr,mk,fill=(TEAL,'^','white') if p==5 else (ESP,'s','white' if delta else ESP)
        c.plot(z,[v]*p,color=clr,mfc=fill,ms=4,mew=.85,ls='none',marker=mk)
        label(c,-2.52,v,txt,clr,dx=-3,ha='right',size=8.0)
    for z in site_origins()[2][2]:
        c.plot([z,z],[.936,1.23],lw=.6,color=GRID,zorder=1)
    label(c,-1.74,.565,'125 sites',TEAL,size=7.2)
    label(c,1.79,.565,'64 sites',ESP,size=7.2)
    label(c,1.79,.424,'induced',ESP,size=7.0)
    label(c,1.79,.29,'pairs only',ESP,size=7.0)
    return fig

def accuracy():
    fig=canvas(169)
    titles=['Dipole solver tolerance (debye)','PME splitting parameter at 0.9 nm',
            'Force and dipole errors at fixed solver tolerance','ESP force error at 1.2 nm (30³) minus 0.6 nm (90³)',
            'Grids selected at each cutoff','Throughput at each common cutoff']
    a,b,c,d,e,f=[panel(fig,le,title,21+i%2*88,10+i//2*54,65,36,18)
               for i,(le,title) in enumerate(zip('abcdef',titles))]
    rr=read('response_c5')
    from output_checks import inversion
    first=next(inversion())
    groups=[('A-21k','PME'),('A-21k','ESP'),('A-21k','48'),('L1','PME'),('L1','ESP')]
    for i,(case,m) in enumerate(groups):
        for j,(field,col,mk,title) in enumerate([('affected_force_rrms',ESP,'o','Force'),
                                      ('induced_dipole_rrms',ALT,'^','Dipole')]):
            for l,tol in enumerate(('0.0001','1e-06')):
                if m=='48':
                    if not l:continue
                    v=first[MET[j]]
                else:v=float(one(rr,case=case,method=m,mutual_epsilon=tol)[field])
                a.plot(i+(j-.5)*.20+((l-.5)*.42 if m!='48' else 0),v*1e4,marker=mk,
                       color=col,ms=4.45,ls='none',mew=.9,mfc='white' if l else col)
    a.set(ylim=(0,2.02),xlim=(-.54,4.54),xticks=range(5),
          xticklabels=['PME\n147³','ESP\n60³','ESP\n48³*','PME\n224³','ESP\n96³'],
          ylabel='Maximum error / $10^{-4}$',yticks=[0,.5,1,1.5])
    guides(a,'y',1)
    a.axvline(2.50,ymax=.778,lw=.60,color=GRID)
    label(a,1,1.523,'A-21k',PME,size=7.65)
    label(a,3.55,1.523,'1EZG',PME,size=7.65)
    for i,(clr,mk,tag) in enumerate([(ESP,'o','Force'),(ALT,'^','Dipole')]):
        x=.02+1.21*i
        a.plot(x-.27,1.838,marker=mk,color=clr,ms=4.4,ls='none')
        label(a,x-.085,1.838,tag,clr,ha='left',size=7.5)
    label(a,1.867,1.838,'Input',ha='left',size=7.55)
    for i in [0,1]:
        x=2.78+.948*i
        for j,(clr,mk) in enumerate([(ESP,'o'),(ALT,'^')]):
            a.plot(x+.175*j,1.838,marker=mk,color=clr,ms=4.25,mew=.9,mfc='white' if i else clr,ls='none')
        label(a,x+.305,1.838,'$10^{-6}$' if i else '$10^{-4}$',ha='left',size=8.0)
    from seven_cutoffs import screened
    points=screened()
    def values(m,r,n,j=0):
        return np.max(points[(m,r,n,j)]['within'],axis=0)[:2]*1.e4
    b.set(xlim=(81,115),ylim=(0,1.535),xticks=[84,96,100,112],yticks=[0,.25,.5,.75,1,1.25],
          yticklabels=['0','0.25','0.5','0.75','1','1.25'],
          ylabel='Maximum error / $10^{-4}$',xlabel='Grid points per dimension')
    guides(b,'y',1)
    grid=[84,96,100,112]
    for j in [0,1]:
        for z,(col,mk) in enumerate([(ESP,'o'),(ALT,'^')]):
            y=[values('PME',9,n,j)[z] for n in grid]
            b.plot(grid,y,marker=mk,lw=1,ms=4.1,mew=.9,mfc='white' if j else col,
                   color=col,ls=(0,(3.6,2.3)) if j else '-')
        yy=.575 if j else 1.363
        for dx,col,mk in [(0,ESP,'o'),(1.67,ALT,'^')]:
            b.plot(91.6+dx,yy,color=col,ls='none',marker=mk,ms=4.1,mew=.9,mfc='white' if j else col)
        label(b,94.85,yy,r'$\beta$ = '+('3.118' if j else '2.918'),ha='left',size=8.0)
    c.set(xlim=(-.84,5.68),ylim=(.575,1.397),xticks=[.055,1.256,3.265,4.466],
          xticklabels=['Force','Dipole']*2,yticks=[.6,.8,1,1.2],yticklabels=['0.6','0.8','1','1.2'],
          ylabel='Maximum error / $10^{-4}$')
    guides(c,'y',1)
    c.axvline(2.398,ymax=.845,color=GRID,lw=.6)
    for x,col,style,txt in [(-.615,TEAL,'-','Both pass'),(2.18,ALT,(0,(3,1.75)),'Dipole above target')]:
        c.plot([x,x+.44],[1.334,1.334],color=col,ls=style,lw=1.15)
        label(c,x+.55,1.334,txt,col,ha='left',size=7.45)
    for i,(method,grid1,rc2,grid2) in enumerate([('PME',126,9,84),('ESP',90,12,30)]):
        x=np.array([.055,1.256])+i*3.21
        label(c,x[0]+.70,1.206,method,size=7.8)
        for j,(r,n) in enumerate([(6,grid1),(rc2,grid2)]):
            y=values(method,r,n,int(not i and not j))
            co=ALT if j else TEAL
            x[0]=.055+i*3.21+(.089 if j else -.089)
            c.plot(x,y,color=co,ls=(0,(3,1.75)) if j else '-',lw=1.15)
            c.plot(x[1],y[1],color=co,ms=4.35,marker='^',ls='none',mew=.95,mfc='white' if j else co)
            c.plot(x[0],y[0],color=co,ms=3.8,marker='o',ls='none',mew=.95,mfc='white' if j else co)
            dy=(-6.3 if j else (10.2 if i else 6.3))
            label(c,x[0]-.09,y[0],f'{y[0]:.3f}',co,ha='right',dy=dy,size=7.35)
            label(c,x[1]+.15,y[1],f'{r/10:.1f} nm\n{n}³',co,ha='left',dy=5 if j and i else 0,size=7.4)
    from paired_checks import force_difference
    cases=list(force_difference())
    x=np.arange(15)+.86*(np.arange(15)//5)
    d.set(xlim=(-.92,16.62),ylim=(-.823,2.58),yticks=[-.5,0,.5,1,1.5],
          xticks=x[[0,2,4,5,7,9,10,12,14]],
          xticklabels=['15','17','19','20','60','100','20','60','100'],
          ylabel='Δ force error (×$10^{-5}$)')
    d.yaxis.set_label_coords(-.142,.345)
    guides(d,'y',0)
    for i in (4.93,10.79):d.axvline(i,ymax=.671,lw=.68,color=GRID)
    d.spines['left'].set_bounds(-.823,1.53)
    excess=np.array([row['coarse_dipole']>1.e-4 for row in cases])
    assert excess.sum()==13 and all(max(row['solved30'],row['solved90'],row['fine_dipole'])<=1.e-4 for row in cases)
    # The categorical strip uses the same frame positions and no force scale.
    status=d.inset_axes([0,.79,1,.196])
    status.set(xlim=d.get_xlim(),ylim=(0,1))
    status.set_axis_off()
    status.plot(d.get_xlim(),[.015,.015],color=GRID,lw=.65)
    for mask,face in ((excess,ALT),(~excess,'white')):
        status.plot(x[mask],np.full(mask.sum(),.285),ls='none',marker='^',ms=4.1,mew=.92,mfc=face,color=ALT)
    label(status,-.50,.8,'30³ dipoles',INK,ha='left',size=7.5)
    for xx,mask,face,tag in ((5.4,excess,ALT,'Fail'),(11.37,~excess,'white','Pass')):
        status.plot(xx,.8,ls='none',marker='^',ms=4.1,mfc=face,mew=.92,color=ALT)
        label(status,xx+.61,.8,f'{tag} ({mask.sum()})',INK,ha='left',size=7.4)
    for i,title in enumerate(('Initial frame','Run 1 (ps)','Run 2 (ps)')):
        d.text((2.92+5.86*i)/17.54,-.205,title,transform=d.transAxes,fontsize=7.4,
               ha='center',va='center',color=INK)
    top,low=[np.array([v[k+'_difference']*1.e5 for v in cases]) for k in ['fixed','solved']]
    d.vlines(x,low,top,color='#9BA6B2',lw=.8,zorder=1)
    for vals,col,shape,title,face in [(top,PME,'o','Fixed dipoles','white'),(low,ESP,'s','Recomputed',ESP)]:
        d.plot(x,vals,color=col,mfc=face,ms=4.1,mew=.94,marker=shape,ls='none',zorder=3,label=title)
    d.legend(loc='upper center',bbox_to_anchor=(.505,.777),ncol=2,borderaxespad=.10,handlelength=1,fontsize=7.4)
    close=int(np.argmin(np.abs(low)))
    assert close==12 and low[close]<0
    d.annotate(f'{low[close]:.4f}'.replace('-','−'),xy=(x[close],low[close]),xytext=(x[close],-.634),
               ha='center',va='center',fontsize=7.65,color=ESP,
               arrowprops=dict(arrowstyle='-',lw=.79,color=ESP,shrinkA=1,shrinkB=3.1))
    from grid_tradeoff import same_cutoff
    trade=list(same_cutoff())
    xx=np.arange(6,13)
    for ax in (e,f):
        ax.set(xlim=(5.58,12.42),xticks=xx,xticklabels=[f'{i/10:.1f}' for i in xx],
               xlabel='Electrostatic cutoff (nm)')
    e.set(ylim=(.041,4.42),yscale='log',yticks=[.05,.1,.2,.5,1,2],
          yticklabels=['0.05','0.1','0.2','0.5','1','2'],ylabel='Grid points (millions, log scale)')
    e.yaxis.set_minor_locator(NullLocator())
    for i,r in zip(xx,trade):
        v=[r[m+'_points']/1e6 for m in ('PME','ESP')]
        e.vlines(i,v[1],v[0],color=GRID,lw=1.3)
        for y,(m,col,mk) in zip(v,METHODS):
            e.plot(i,y,color=col,marker=mk,ms=4.6,mew=.95,mfc='white' if m=='PME' else col,ls='none')
            if i in (6,9):label(e,i,y,str(r[m+'_N'])+'³',col,dy=9 if m=='PME' else -9.5,size=7.45)
    for xm,(m,col,mk) in zip([9.25,10.94],METHODS):
        e.plot(xm,2.38,marker=mk,color=col,ls='none',ms=4.6,mew=.95,mfc='white' if m=='PME' else col)
        label(e,xm+.22,2.38,m,col,ha='left',size=7.5)
    f.set(ylim=(.756,1.433),yticks=[.8,.9,1,1.1,1.2,1.3,1.4],ylabel='PME time / ESP time')
    guides(f,'y',1)
    for i,r in zip(xx,trade):
        low,high=r['min_pair'],r['max_pair']
        y=r['ratio']
        color=ESP if r['passed'] else ALT
        f.errorbar(i,y,yerr=[[y-low],[high-y]],fmt='s',color=color,ms=4.5,mew=.95,capsize=2.18,
                   mfc=color if r['passed'] else 'white',lw=1)
        if i in (6,9):
            label(f,i,high if i==6 else low,f'{y:.3f}',color,dy=10.3 if i==6 else -10,dx=1.6 if i==6 else 0,size=7.5)
    label(f,11.95,1.278,'ESP faster',ESP,ha='right',size=7.45)
    f.annotate('PME dipoles above target\non 4 of 10 later frames',
               xy=(10,trade[4]['ratio']),xytext=(9.86,1.155),textcoords='data',
               color=ALT,ha='center',va='center',size=7.2,
               arrowprops=dict(arrowstyle='-',color=ALT,lw=.65,shrinkA=3,shrinkB=4))
    label(f,6.04,.856,'PME faster',PME,ha='left',size=7.45)
    return fig

def offset_diagnostics(e,f):
    from origin_checks import archived,SHIFTS
    rec=archived()
    def delta(k,v):
        def values(n):
            a=np.array([r[k] for r in rec if r['N']==n and [r[t] for t in ('dx','dy','dz')]==list(v)])
            assert len(a)==15
            return a
        return (values(30)-values(90))*1.e5
    frame_x=np.arange(15)+.84*(np.arange(15)//5)
    for ax in [f]:
        guides(ax,'y',0)
        for j in [4.92,10.76]:ax.axvline(j,ymax=.815,color=GRID,lw=.6,zorder=0)
        ax.set(xlim=(-.77,16.45),xticks=frame_x[[0,2,4,5,7,9,10,12,14]],
               xticklabels=['15','17','19','20','60','100','20','60','100'],
               ylabel='30³ − 90³ force error (×$10^{-5}$)')
        ax.tick_params(axis='x',labelsize=7.1)
        for i,tag in enumerate(('Initial frame','Run 1 (ps)','Run 2 (ps)')):
            ax.text((2.77+5.84*i)/17.22,-.205,tag,transform=ax.transAxes,fontsize=7.35,
                    ha='center',va='center',color=INK)
    # Evaluate both grids against the same independent double-precision reference.
    data=read('static_particles')
    e.set(xlim=(-.55,1.55),ylim=(.892,1.117),xticks=[0,1],xticklabels=['Reference\ndipoles','Recomputed\ndipoles'],
          yticks=[.9,.95,1,1.05,1.10],yticklabels=['0.90','0.95','1.00','1.05','1.10'],
          ylabel='Force error / $10^{-4}$')
    guides(e,'y',1)
    for n,co,sym,tag in [(90,TEAL,'o','0.6 nm, 90³'),(30,ALT,'s','1.2 nm, 30³')]:
        sel=[u for u in data if int(u['grid'])==n and u['design']=='cutoff']
        u,v=[np.array([float(p[h]) for p in sel])*1e4 for h in ['fixed_mu_force','force_RRMS']]
        assert len(u)==5 and np.argmax(u)==np.argmax(v)
        for a0,b0 in zip(u,v):
            top=a0==max(u)
            e.plot([0,1],[a0,b0],color=co,lw=1.30 if top else .63,alpha=1.0 if top else .61,marker=sym,
                   ms=4.2 if top else 2.75,mew=.75,mfc=co if top else 'white',zorder=4 if top else 2)
        label(e,-.075,max(u),f'{max(u):.3f}',co,ha='right',size=7.4)
        label(e,1.082,max(v),f'{max(v):.3f}',co,ha='left',dy=3.7 if n==90 else -4.0,size=7.4)
        label(e,.28 if n==90 else .62,.919 if n==90 else 1.070,tag,co,size=7.5)
    f.set(ylim=(-.73,.37),yticks=[-.6,-.4,-.2,0,.2])
    for i,v in enumerate(SHIFTS[1:]):
        y=delta('force',v)
        clr=[ESP,ALT,PME][i]
        f.plot(frame_x+.30*(i-1),y,marker=['o','^','s'][i],ls='none',ms=3.35,mew=.75,
               color=clr,mfc='white' if i==2 else clr,label=['Along x','Along y','Diagonal'][i])
    axx=delta('force',SHIFTS[1])[12]
    f.annotate('60 ps, +0.0072',xy=(frame_x[12]-.30,axx),xytext=(13.48,.142),ha='center',va='center',
               color=ESP,fontsize=7.4,arrowprops=dict(arrowstyle='-',lw=.7,color=ESP,shrinkB=3))
    f.legend(loc='upper center',ncol=3,fontsize=7.0,columnspacing=.91,handlelength=.82,borderaxespad=.55)

def cutoffs():
    import joint_tuning as joint
    height=176
    fig=canvas(height)
    titles=['Joint errors and counts below target','Charge fit at 0.60 nm on 90³',
            'Step time and relative throughput','Separately timed operations',
            'Atomic multipole force on new frames','Direct-channel dipoles on new frames']
    a,b,c,d,e,f=[panel(fig,le,title,21+i%2*88,[16,76.5,137][i//2],65,[34,34,30][i//2],18)
                 for i,(le,title) in enumerate(zip('abcdef',titles))]
    channels=[('Multipole force',ESP,'o'),('Induced dipole',ALT,'^')]
    from window_origin import pairs,maxima,layouts,metrics
    settings=list(maxima(list(pairs())))
    matched=next(v for v in settings if v['N']==90 and v['scalar']=='charge')
    cpu=np.array([[matched[m+'_'+tag] for m in metrics] for tag in layouts])*1.e4
    hi='#005989'
    gray='#929DA6'
    for ax in (a,b):
        ax.set(xticks=range(3),xticklabels=['Five points','Four aligned','Four staggered'],
               xlim=(-.50,2.50))
        guides(ax,'y',1)
    a.set(yscale='log',ylim=(.2,12.9),yticks=[.25,.5,1,2,4],yticklabels=['0.25','0.5','1','2','4'],
          ylabel='Peak joint error / $10^{-4}$')
    a.yaxis.set_minor_locator(NullLocator())
    for v in sorted(settings,key=lambda v:v is matched):
        selected=v is matched
        a.plot(np.arange(3),[v['joint_'+tag]*1.e4 for tag in layouts],
               lw=1.48 if selected else .78,color=hi if selected else gray,
               marker='D' if selected else 'o',mfc=hi if selected else 'white',
               mew=.78,ms=4.36 if selected else 3.3,zorder=4 if selected else 2)
    for i,tag in enumerate(layouts):
        n=sum(v['pass_'+tag] for v in settings)
        c5=[v for v in settings if v['scalar'] in ('charge','rank')]
        n5=sum(v['pass_'+tag] for v in c5)
        label(a,i,9.60,f'All   {n}/12',size=7.65)
        label(a,i,5.83,f'C$^5$   {n5}/{len(c5)}',size=8.0)
    fig.legend(handles=[Line2D([],[],color=hi,marker='D',ms=4.2,lw=1.27,label='Charge fit on 90³'),
                        Line2D([],[],color=gray,marker='o',mfc='white',ms=3.9,lw=.84,label='Other settings')],
               loc='center',bbox_to_anchor=(53.5/180,1-4/height),ncol=2,handlelength=1.8,fontsize=7.55)
    fig.legend(handles=[Line2D([],[],color=col,marker=sym,ms=4.65,ls='none',label=title)
                        for title,col,sym in channels],loc='center',bbox_to_anchor=(141.5/180,1-4/height),
               ncol=2,handlelength=1,fontsize=7.55)
    b.set(ylabel='Maximum error / $10^{-4}$',ylim=(.48,1.49),yticks=[.6,.8,1,1.2,1.4])
    for j,(_,col,mk) in enumerate(channels):
        for i,y in enumerate(cpu[:,j]):
            x=i+(j-.5)*.45
            b.plot(x,y,ls='none',marker=mk,ms=4.92,color=col)
            label(b,x,y,f'{y:.3f}',col,dy=(-11 if j==0 else 11),size=7.7)
    fig.text(.5,1-57.3/height,'CPU   ·   15 frames   ·   One reference at 0.90 nm',ha='center',va='center',size=7.7,color=MUTED)
    series=[('PME',PME,'o','white'),('ESP, five points',TEAL,'^','white'),('ESP, four points',ESP,'s',ESP)]
    key(fig,[Line2D([],[],color=col,label=m,marker=sym,ms=4.6,ls='none',mfc=fill)
             for m,col,sym,fill in series],y=64.6)
    costs=joint.times()
    winners=joint.winners()
    E,P=winners['ESP'],winners['PME']
    pm0=joint.previous[1]
    points=[pm0,P,joint.mate(E),E]
    assert [q[2] for q in points]==[108,84,90,90] and all(len(costs[k])==3 for k in points)
    c.set(xlim=(-.57,3.57),xticks=range(4),xticklabels=['108³','84³','5 points','4 points'],
          ylabel='Step time (ms)',ylim=(3.93,6.18),yticks=[4.25,4.5,4.75,5,5.25,5.5],
          yticklabels=['4.25','4.50','4.75','5.00','5.25','5.50'])
    c.axvline(1.5,color=GRID,lw=.72)
    for j,title in enumerate(['PME at 0.70 nm','ESP at 0.60 nm']):
        x=2*j+.5
        c.text(x,-.235,title,transform=c.get_xaxis_transform(),ha='center',va='center',size=7.75)
        label(c,x,5.96,[r'$\alpha_\mathrm{E} r_c = 3.118$','Charge fit on 90³'][j],size=8.1)
    label(c,2.5,5.60,'Relative to PME on 84³',PME,size=7.45)
    for i,col in [(2,TEAL),(3,ESP)]:
        gain=costs[P].mean()/costs[points[i]].mean()
        label(c,i,5.34,f'{gain:.3f}×',col,size=8.1)
    gain=costs[points[2]].mean()/costs[points[3]].mean()
    label(c,2.5,5.075,f'+{100*(gain-1):.1f}% vs five points',ESP,size=7.3)
    c.plot([1.32,3.5],[costs[P].mean()]*2,color=PME,ls=(0,(3,2.3)),lw=.64)
    for i,q in enumerate(points):
        y=costs[q]
        m,col,sym,fill=series[[0,0,1,2][i]]
        c.plot([i-.32,i+.32],[y.mean()]*2,lw=.93,color=col)
        c.plot(i+np.arange(-1,2)*.165,y,ls='none',marker=sym,color=col,mfc=fill,mew=.92,ms=4.25)
        label(c,i,max(y) if i<2 else min(y),f'{y.mean():.3f}',col,dy=9.5 if i<2 else -10.6,size=7.4)
    ps=joint.bykey('profile')
    names=['direct','spread','FFT','interpolation']
    example=[winners['PME'],joint.mate(winners['ESP']),winners['ESP']]
    assert all(k in ps for k in example) and example[1][-1]%2==0
    for j,k in enumerate(example):
        m,col,sym,fill=series[j]
        values=joint.components(ps[k]['records'])
        means=np.array([np.mean(values[z]) for z in names])
        d.plot(np.arange(4)+(j-1)*.196,means,ls='none',marker=sym,mfc=fill,
               mew=.96,ms=4.7,color=col)
        if j==0:label(d,.804,means[1],f'{means[1]:.3f}',col,dy=10.4,size=7.35)
        if j==1:label(d,1,means[1],f'{means[1]:.3f}',col,dx=-6.2,dy=3,size=7.35,ha='right')
        if j==2:label(d,1.196,means[1],f'{means[1]:.3f}',col,dx=6.3,dy=-.5,size=7.35,ha='left')
    d.set(xlim=(-.57,3.57),xticks=range(4),xticklabels=['Direct','All spreading','FFT','Gather'],
          xlabel='Operation',ylabel='Time per evaluation (ms)',ylim=(0,2.39))
    fig.text(.467,1-124.4/height,'GPU   ·   20 later frames   ·   Two references',ha='right',va='center',size=8.0)
    fig.legend(handles=[Line2D([],[],color=col,label='Evaluated with '+m,marker=mk,ms=4.5,ls='none',
                mfc='white' if m=='PME' else col) for m,col,mk in METHODS],loc='center left',
               bbox_to_anchor=(.507,1-124.4/height),ncol=2,handlelength=1.1,fontsize=7.7)
    holdout=joint.validate_screen('holdout')
    with np.load(joint.DATA/'holdout.npz') as arch:
        arrays={k:arch[k].copy() for k in ('methods','seeds','times_ps')}
    # Reorder by the plotted groups, not the storage order in holdout.npz.
    groups = [(s,m) for s in joint.seeds for m in ('PME','ESP')]
    for j,ax in enumerate((e,f)):
        ax.set(xlim=(-1.2,23.12),ylim=(.72,1.037),yticks=[.75,.8,.85,.9,.95,1],ylabel='Error / $10^{-4}$',
               xticks=[v*5.96+2 for v in range(4)],xticklabels=['PME 1','ESP 1','PME 2','ESP 2'])
        guides(ax,'y',1)
        for x0 in (4.98,10.94,16.90):ax.axvline(x0,color=GRID,lw=.75)
        for i,(seed,generator) in enumerate(groups):
            inds=(arrays['seeds']==seed)&(arrays['methods']==generator)
            assert list(np.round(arrays['times_ps'][inds]))==[20,40,60,80,100]
            for m,col,sym in METHODS:
                y=joint.matrices(holdout[winners[m]])[:,inds,j].max(axis=0)*1.e4
                ax.plot(i*5.96+np.arange(5),y,color=col,ms=4.05,marker=sym,ls='none',
                        mfc='white' if m=='PME' else col,mew=.85)
    return fig

def transfer():
    from relative_origin import archived as alignments
    from split_origin import archived as by_split
    import implementation_controls as ctrl
    fig=canvas(183)
    titles=['Charge fit at 0.60 nm, reference at 0.90 nm','Cancellation of dipole errors on 90³',
            'Joint error on 90³ at 0.60 nm','Joint error on 84³ at 0.70 nm',
            'GPU implementations at fixed settings','Throughput of four-point ESP (D)']
    a,b,c,d,e,f=[panel(fig,le,title,24+i%2*88,10+i//2*57.6,62,40 if i>=4 else 33,21)
                 for i,(le,title) in enumerate(zip('abcdef',titles))]
    fig.text(.5,1-113.1/183,'Spread threads per atom     1 for A     ·     4 for D     ·     32 for B, C, E, F and G          * Initial convolution omitted',ha='center',va='center',size=7.8,color=MUTED)
    fig.text(.5,1-179/183,'ESP 90³ at 0.60 nm   ·   PME 84³ at 0.70 nm   ·   35 frames   ·   Two references   ·   Five timing blocks',ha='center',va='center',size=7.8,color=MUTED)
    # Performance and accuracy were measured separately on the same paths.
    from search_coverage import paired
    scores=list(paired())
    peak={k:max(r[k] for r in scores)*1e4 for k in ctrl.ARMS}
    assert {f'{peak[k]:.3f}' for k in 'ABG'}=={'0.908'}
    rel=alignments()
    ca=[v for v in by_split() if int(v['N'])==90 and v['scalar'] in ('charge','rank')]
    def interval(ax,x,vec,color,marker):
        ax.vlines(x,vec.min(),vec.max(),lw=1.05,color=color)
        ax.hlines([vec.min(),vec.max()],x-.072,x+.072,lw=.76,color=color)
        ax.plot([x],[vec.mean()],marker=marker,color=color,ms=3.55,mew=.78,
                mfc='white' if marker=='o' else color,ls='none')
    guides(a,'y',1)
    a.set(xlim=(-.45,3.45),xticks=range(4),xticklabels=['0 (staggered)','1','2','3 (aligned)'],
          xlabel='Number of aligned axes',
          ylim=(.65,1.4),yticks=[.7,.9,1.1,1.3],ylabel='Relative RMS error / $10^{-4}$')
    for k,col,sym in [('force',ESP,'o'),('dipole',ALT,'^')]:
        vals=[]
        for j in range(4):
            y=np.array([float(v[k])*1e4 for v in rel if sum(float(v[q]) for q in ('dx','dy','dz'))==.5*j])
            interval(a,j,y,col,sym)
            vals.append(y.mean())
        a.plot(np.arange(4),vals,color=col,lw=.94,zorder=1)
    label(a,.24,1.245,'Induced dipole',ALT,ha='left',size=7.6)
    label(a,1.93,.75,'Multipole force',ESP,size=7.6)
    from mesh_energy import evaluate
    groups=list(evaluate(ca))
    assert len(groups)==140
    guides(b,'y',0)
    b.axvline(1.5,lw=.72,color=GRID)
    b.set(xlim=(-.58,3.58),xticks=range(4),xticklabels=['Aligned','Staggered']*2,
          ylabel='Cosine between errors',ylim=(-.59,.62),
          yticks=[-.4,-.2,0,.2,.4],yticklabels=['−0.4','−0.2','0','0.2','0.4'])
    for i,name in enumerate(('charge','rank')):
        b.text(2*i+.5,-.245,name.capitalize()+' fit',ha='center',va='center',size=7.75,transform=b.get_xaxis_transform())
        for j,(geom,col,sym) in enumerate([('aligned',ALT,'o'),('staggered',ESP,'s')]):
            z=[v for v in groups if v['geometry']==geom and v['scalar']==name]
            assert len(z)==35
            k=2*i+j
            limits=np.array([v['cosine_limit'] for v in z])
            cosines=np.array([float(v['cosine']) for v in z])
            b.fill_between([k-.49,k+.49],min(limits),max(limits),lw=0,color='#B8C5D2',zorder=0)
            interval(b,k,cosines,col,sym)
            label(b,k,cosines.mean(),f'{cosines.mean():.2f}'.replace('-','−'),col,dy=10 if not j else (-10 if not i else 10),size=7.2)
        label(b,2*i+.5 if not i else 2.286,-.118 if not i else -.348,'Pass below',PME,size=7.25)
    from mesh_energy import thresholds
    keys=list(thresholds())
    fig.text(.5,1-56/183,'Grid offsets on the CPU   ·   ESP windows for all splits   ·   15 screening frames + 20 later frames   ·   Reference at 0.90 nm',
             ha='center',va='center',fontsize=7.8,color=MUTED)
    for j,(ax,n) in enumerate([(c,90),(d,84)]):
        data=[v for v in keys if v['N']==n]
        marks=[0,1,2,3,4,5]
        ax.set(yticks=marks,yticklabels=['β = 2.918','β = 3.118','β = 3.220','Rank fit','Charge fit','Single mode'],
               ylim=(5.65,-2.57),xlabel='Peak decrease (%)',xlim=(-3,84),
               xticks=[0,10,20,30,40])
        for y,group in ((1,'Gaussian'),(4,'Prolate')):
            ax.text(-.314,y,group,transform=ax.get_yaxis_transform(),fontsize=7.35,ha='center',va='center',
                    rotation=90,rotation_mode="anchor",clip_on=False,color=INK)
        ax.axhline(2.5,color=GRID,lw=.66)
        ax.axvline(42.7,lw=.6,color=GRID)
        ax.spines['bottom'].set_bounds(0,40)
        ax.xaxis.label.set_x(23/87)
        label(ax,63.1,-1.87,'Peak joint error / $10^{-4}$',INK,size=7.8)
        label(ax,53,-.85,'Aligned',PME,size=7.75)
        label(ax,62.4,-.85,'→',MUTED,size=7.2)
        label(ax,73.2,-.85,'Staggered',ESP,size=7.55)
        for i,v in enumerate(data):
            x,y=v['joint_lower_inclusive']*1e4,v['joint_upper_exclusive']*1e4
            change=v['relative_decrease_percent']
            if x<=1<y:
                ax.axhspan(i-.48,i+.48,facecolor='#E4EFF7',lw=0,zorder=0)
            ax.plot([0,change],[i,i],color=ESP,lw=1.2,solid_capstyle='butt')
            ax.plot(change,i,ls='none',marker='o',color=ESP,ms=3.9,mew=.45)
            label(ax,change,i,f"{v['relative_decrease_percent']:.1f}%",INK,dx=5,ha='left',size=7.7)
            label(ax,53,i,f'{y:.3f}',PME,size=7.95)
            label(ax,73.2,i,f'{x:.3f}',ESP,size=7.95)
    times=ctrl.times()
    # Mean step times and unrounded peak errors come from separate records.
    # Use the exact coordinate pair for every path, including near ties.
    e.set(xlim=(3.86,5.01),ylim=(.774,1.014),
          xticks=[4,4.2,4.4,4.6,4.8,5.0],yticks=[.80,.85,.90,.95,1],
          xlabel='Mean step time (ms)',ylabel='Peak joint error / $10^{-4}$')
    guides(e,'y',1)
    # Direct labels leave the three near-coincident error levels visible.
    annotations={
        'F':('F  ESP 5*',-6,0,'right'),'C':('C  ESP 5',6,0,'left'),
        'D':('D  ESP 4 (4 threads)',-10,9,'right'),'E':('E  ESP 4 (32 threads)',8,-9,'left'),
        'G':('G  Modified PME*',-12,-12,'left'),'B':('B  Modified PME',6,0,'left'),
        'A':('A  Original PME',4,-11,'right')}
    for k,(desc,dx,dy,ha) in annotations.items():
        x=times[k].mean()
        y=peak[k]
        col,mk,fill=(PME,'o','white') if k in 'ABG' else ((ESP,'s',ESP) if k in 'DE' else (TEAL,'^','white'))
        e.plot([x],[y],marker=mk,mec=col,mfc=fill,ms=4.5,lw=0,mew=.94,zorder=3)
        if k in 'DE':
            e.annotate('',(x,y),xytext=(dx,dy),textcoords='offset points',
                       arrowprops=dict(arrowstyle='-',lw=.68,color=col,shrinkA=1,shrinkB=3.1))
        label(e,x,y,desc,col,dx=dx,dy=dy,ha=ha,size=7.5)
    f.set(xlim=(.862,1.143),xticks=[.9,.95,1,1.05,1.10],
          xticklabels=['0.90','0.95','1.00','1.05','1.10'],
          yticks=range(6),yticklabels=[k+'  '+name+f'\n{times[k].mean():.3f} ms' for k,name in zip('ABGCFE',['Orig. PME','Mod. PME','Mod. PME*','ESP 5','ESP 5*','ESP 4'])],
          ylim=(5.53,-1.03),xlabel='Throughput ratio (D / labelled method)')
    guides(f,'x',1)
    for y in [.5,2.5,4.5]:
        f.axhline(y,color=GRID,lw=.66)
    label(f,.931,-.755,'D slower',MUTED,size=7.5)
    label(f,1.072,-.755,'D faster',ESP,size=7.5)
    for j,arm in enumerate('ABGCFE'):
        ratio=times[arm]/times['D']
        avg=times[arm].mean()/times['D'].mean()
        col=[ESP,PME,PME,TEAL,TEAL,ESP][j]
        f.vlines(avg,j-.383,j+.383,color=col,lw=1.08,zorder=2)
        f.plot(ratio,j+np.linspace(-.355,.355,5),marker=['s','o','o','^','^','s'][j],
               mfc='white',mec=col,ms=2.45,mew=.69,ls='none',zorder=3)
        if arm in 'FE':
            label(f,.926,j,f'D faster in {np.count_nonzero(ratio>1)}/{len(ratio)}',PME,size=7.4)
        edge=min(ratio) if not j else max(ratio)
        label(f,edge,j,f'{avg:.3f}',col,dx=-6.3 if not j else 6.3,
              ha='right' if not j else 'left',size=7.55)
    return fig

def cutoff_survey(_):
    import seven_cutoffs as seven
    x,best=seven.validate()
    tests=list(seven.comparisons())
    result=list(seven.finalists())
    return cutoff_plot(x,best,tests,result)
def cutoff_plot(x,best,tests,result):
    import seven_cutoffs as seven
    edges={(t['method'],round(t['rc_nm']*10)) for t in seven.boundaries() if t['smallest_N']}
    fig=canvas(182)
    titles=['Step time in A-21k water','Matched and separately chosen cutoffs',
            'PME on ten new configurations','ESP on ten new configurations',
            'Coarsening the PME grid at 0.7 nm','Changing the ESP fit at 0.6 nm']
    a,b,c,d,e,f=[panel(fig,le,title,21+88*(i%2),[16.6,76.5,136.4][i//2],65,32.5,18)
                 for i,(le,title) in enumerate(zip('abcdef',titles))]
    key(fig,[Line2D([],[],color=c,label=m,marker=mk,ms=4.6,lw=1.10,mfc='white' if m=='PME' else c)
             for m,c,mk in METHODS]+[Line2D([],[],ls='none',label='* Smallest grid tested at this cutoff')])
    rc=np.arange(6,13)
    names=[f'{v/10:.1f}' for v in rc]
    a.set(xlim=(5.57,12.51),xticks=rc,xticklabels=names,ylim=(3.20,11.24),
          yticks=[4,5,6,7,8,9,10],xlabel='Electrostatic cutoff (nm)',ylabel='Step time (ms)')
    for j,(m,col,mk) in enumerate(METHODS):
        ks=[next(k for k in x if k[:2]==(m,r)) for r in rc]
        times=np.asarray([x[k] for k in ks])
        means=times.mean(axis=1)
        indices=rc+(j-.5)*.085
        a.errorbar(indices,means,yerr=[means-times.min(1),times.max(1)-means],color=col,fmt=mk+'-',lw=1.14,
                   capsize=2.45,elinewidth=.85,mew=.86,ms=4.3,mfc=col if j else 'white')
        for i,k in enumerate(ks):
            high=(i<3)==(m=='PME')
            label(a,indices[i],means[i],str(k[2])+('*' if k[:2] in edges else ''),col,dy=9.4 if high else -9.4,size=7.45)
    guides(b,'y',1)
    b.axvline(6.55,color=GRID,lw=.65)
    for i,t in enumerate(tests):
        pos=i if i<7 else 7.56
        y=t['ratio']
        z=TEAL if i==7 else ESP
        lower,upper=t['min_pair'],t['max_pair']
        b.errorbar(pos,y,[[max(0,y-lower)],[max(0,upper-y)]],color=z,fmt='s' if i<7 else 'D',
                   ms=4.15,elinewidth=1.0,capsize=2.2,mew=.9,mfc=z if t['passed'] else 'white')
        above=i<=3 or i==7
        label(b,pos,upper if above else lower,f'{y:.2f}',z,dy=14.3 if i==3 else (9.4 if above else -11.8),
              dx=1.8 if i==6 else 0,size=7.35)
    b.set(xlim=(-.57,8.49),ylim=(.665,1.472),xticks=[*range(7),7.56],yticks=[.7,.8,.9,1,1.1,1.2,1.3,1.4],
          xticklabels=names+['%.1f / %.1f'%(best['PME'][1]/10,best['ESP'][1]/10)],
          ylabel='PME time / ESP time',xlabel='Electrostatic cutoff (nm)')
    label(b,7.54,1.40,'Finalists',PME,size=7.1)
    channels=[('affected_force','Multipole force',ESP,'o'),('induced_dipoles','Induced dipole',ALT,'^'),('total_force','Total force',PME,'s')]
    key(fig,[Line2D([],[],color=col,marker=sym,ms=4.45,ls='none',mfc='white' if k==2 else col,label=title)
             for k,(_,title,col,sym) in enumerate(channels)],y=64.7)
    for ax,(m,_,_) in zip([c,d],METHODS):
        data=[v for v in result if v['method']==m]
        guides(ax,'y',1)
        for j,(channel,title,color,mk) in enumerate(channels):
            err=[max(t['within_'+channel],t['common_'+channel])*1.e4 for t in data]
            ax.plot(rc+(j-1)*.236,err,color=color,marker=mk,mew=.95,
                    mfc='white' if j==2 else color,ls='none',ms=4.45)
            if m=='PME' and j==1:
                i=int(np.argmax(err))
                label(ax,rc[i],err[i],f'Dipole {err[i]:.3f}',color,dy=10.8,size=7.5)
            if m=='ESP' and j!=1:
                metric='Total' if j==2 else 'Multipole'
                label(ax,6+(j-1)*.236,err[0],f'{metric} {err[0]:.3f}',color,
                      dx=2.8 if j==0 else 4.4,dy=20.2 if j==0 else 9.0,ha='left',size=7.45)
        ax.set(xlim=(5.49,12.51),xticks=rc,xticklabels=names,ylim=(0,1.45),yticks=[0,.25,.5,.75,1],
               yticklabels=['0','0.25','0.5','0.75','1'],ylabel='Maximum error / $10^{-4}$',xlabel='Electrostatic cutoff (nm)')
    from selection_checks import readback
    key(fig,[Line2D([],[],color=col,marker=sym,ms=4.45,ls='none',mfc='white' if k else col,
             label=title+' (double precision)') for k,(_,title,col,sym) in enumerate(channels[:2])],y=124.6)
    rows=list(readback())
    def span(fit,n,k):
        v=np.array([t[k] for t in rows if t['fit']==fit and t['N']==n])*1e4
        assert len(v)==10
        return np.min(v),np.max(v)
    for ax in (e,f):
        guides(ax,'y',1)
        ax.set(ylabel='Maximum error / $10^{-4}$',ylim=(.375,1.56),yticks=[.5,.75,1,1.25,1.5],
               yticklabels=['0.5','0.75','1','1.25','1.5'])
    ns=np.array([72,80,84,90,96,100,108])
    e.set(xlim=(68.5,111),xticks=ns,xlabel='Grid points per dimension')
    label(e,95.6,1.22,'Only 108³ timed in first scan',PME,size=7.05)
    f.set(xlim=(-.57,3.57),xticks=[0,1,2,3],xticklabels=['Rank','Charge']*2,xlabel='Terms used to fit the split')
    f.axvline(1.5,color=GRID,lw=.7)
    for i,n in enumerate([84,90]):
        label(f,2*i+.5,1.433,str(n)+'³',size=7.9)
    for j,(k,_,col,mk) in enumerate(channels[:2]):
        channel=('force','dipole')[j]
        offsets=ns+(j-.5)*1.25
        pm=np.array([span('PME',n,channel)[1] for n in ns])
        # Offset the markers as in panels c and d. These widths are discrete settings.
        e.plot(offsets,pm,marker=mk,color=col,mew=.9,ms=4.25,ls='none',mfc='white' if j else col)
        esp=[span(name,n,channel)[1] for n in (84,90) for name in ('rank5','charge5')]
        f.plot(np.arange(4)+(j-.5)*.208,esp,color=col,marker=mk,ms=4.45,ls='none',mew=.9,mfc='white' if j else col)
        if j==0:
            label(f,1-.104,esp[1],f'{esp[1]:.3f}',col,dy=10,size=7.5)
    label(e,96,1.345,r'$\beta$ = 3.118',PME,size=7.7)
    return fig

def speed():
    from mesh_energy import benchmark_meshes
    height=200
    fig=canvas(height)
    titles=['Grid size in 21,480-atom water','AMOEBA kernel times (60³ ESP for A-21k)',
            'AMOEBA step time at 0.9 nm','HIPPO step time at 0.7 nm',
            'A-21k at 0.90 nm, five screening frames','H100 throughput relative to 147³ PME']
    a,b,c,d,e,f=[panel(fig,le,title,24+i%2*88,15+i//2*50.5,61.5,28.5,21)
                 for i,(le,title) in enumerate(zip('abcdef',titles))]
    fig.text(.018,1-4.2/height,'A-21k',fontsize=8.1,weight='bold',va='center')
    fig.text(.098,1-4.2/height,'60³ ESP',fontsize=7.8,color=ESP,weight='bold',va='center')
    fig.text(.170,1-4.2/height,'FFT profile and 50 ns NVE',fontsize=7.7,va='center')
    fig.text(.461,1-4.2/height,'80³ ESP',fontsize=7.8,color=ESP,weight='bold',va='center')
    fig.text(.533,1-4.2/height,'H200 error test   ·   H100 timing only',fontsize=7.7,va='center')
    fig.legend(handles=[Line2D([],[],color=col,marker=mk,ls='none',mfc='white' if m=='PME' else col,
                               label=m,ms=4.8) for m,col,mk in METHODS],
               bbox_to_anchor=(.971,1-4.2/height),loc='center right',ncol=2,handlelength=.97,columnspacing=1.0,fontsize=7.5)
    data=list(benchmark_meshes())
    # Each row scales its original PME grid to 100 percent.
    a.set(xlim=(0,100),xticks=[0,25,50,75,100],xlabel='Grid points retained by ESP (% of PME)',
          ylim=(3.51,-1.06),yticks=[.5,2,3],yticklabels=['AMOEBA\nCoulomb','HIPPO\nCoulomb','HIPPO\nDispersion'])
    a.axhline(1.5,color=GRID,lw=.6)
    label(a,43,-.77,'PME → ESP',INK,size=7.45)
    label(a,83,-.77,'Retained',INK,size=7.45)
    for i,v in enumerate(data):
        pct=v['remaining_percent']
        a.barh(i,100,height=.70,color='#E6ECF1',lw=0)
        a.barh(i,pct,height=.70,color=ESP,lw=0)
        label(a,43,i,f"{v['PME_width']}³ → {v['ESP_width']}³",INK,size=7.62)
        label(a,83,i,f"{pct:.1f}%",INK,size=7.85)
    rows=list(fft_decomposition())
    for j,(m,clr,mk) in enumerate(METHODS):
        x=np.arange(3)+(j-.5)*.35
        bottom=np.array([v[m+'_other_ns_atom'] for v in rows])
        fft=np.array([v[m+'_fft_ns_atom'] for v in rows])
        b.bar(x,bottom,width=.30,color='#B9C4CE',label='Other kernels' if not j else None)
        b.bar(x,fft,bottom=bottom,width=.30,color=TEAL,label='FFT (values in ns)' if not j else None)
        for k,(x0,v) in enumerate(zip(x,bottom+fft)):
            label(b,x0,bottom[k]*.46,m,INK,size=7.05)
            label(b,x0,v,f'{fft[k]:.3g}',TEAL,dy=6.7,size=7.35)
    b.set(ylim=(0,733),xlim=(-.55,2.55),xticks=range(3),xticklabels=['21.5','171.8','1,374.7*'],
          yticks=[0,100,200,300,400,500,600],xlabel='Atoms (thousands)',ylabel='Time per atom (ns)')
    legend(b,'upper center',2)
    both=[A[0], A[1], 'A-21k-N80', *A[2:]]
    for ax,cases in [(c,both),(d,H)]:
        stamps=['2.7','21.5, 60³','21.5, 80³','171.8†','1,374.7*'] if ax==c else ['21.5‡','171.8','1,374.7*']
        ax.set(xscale='log',xlim=(1.31,3450),xticks=[2,5,10,25,50,100,250,500],
               xticklabels=['2','5','10','25','50','100','250','500'],
               yticks=range(len(cases)),yticklabels=stamps,
               ylim=(len(cases)-.49,-1.03),xlabel='Time per step (ms, log scale)',ylabel='Atoms (thousands)')
        ax.xaxis.set_minor_locator(NullLocator())
        if ax==d: ax.set_ylim(len(cases)-.49,-1.37)
        label(ax,1410,-.67 if ax==c else -.85,'Speedup',TEAL,size=7.24)
        for i,case in enumerate(cases):
            values=[cost(case,k) for k in ('PME','ESP')]
            ax.plot([r['mean'] for r in values],[i-.136,i+.136],lw=1.15,color=GRID,zorder=1)
            for j,(k,col,mk) in enumerate(METHODS):
                v=values[j]
                ax.errorbar(v['mean'],i+(j-.5)*.272,xerr=v['sd'],fmt=mk,color=col,ms=4.35,mew=.87,
                           mfc=col if j else 'white',capsize=1.85,lw=.9,zorder=2+j)
            ratio=matched_results(case)['ratio_all']
            label(ax,1410,i,f'{ratio:.2f}×',TEAL,size=7.9)
        if ax==c:
            label(ax,1.55,-.67,'† Total force above target',PME,ha='left',size=7.8)
        else:
            label(ax,1.55,-1.10,'‡ Net force per water',PME,ha='left',size=7.5)
            label(ax,1.55,-.60,'ESP 1.37× target, PME unavailable',PME,ha='left',size=7.4)
    import fixed_grid
    results=list(fixed_grid.stats())
    widths=[r['ESP_grid'] for r in results]
    assert widths==[40,48,54,60,64,72,80]
    for ax in (e,f):
        ax.set(xlim=(36,84),xticks=widths,xticklabels=[str(n) for n in widths],
               xlabel='ESP grid points per dimension')
    e.set(yscale='log',ylim=(.56,46),yticks=[1,2,5,10,20,40],
          yticklabels=['1','2','5','10','20','40'],ylabel=r'Peak joint error ($\times 10^{-5}$)')
    e.yaxis.set_minor_locator(NullLocator())
    base=results[-1]['PME_max_joint']*1.e5
    assert all(r['PME_max_joint']*1.e5==base for r in results)
    guides(e,'y',10)
    e.axhline(base,color=PME,lw=.85,ls=(0,(1.2,1.6)),zorder=1)
    label(e,82,13.5,'Joint target',PME,ha='right',size=7.5)
    from run_linkage import same_job
    paired_pme=max(t['H200_PME'] for t in same_job())*1.e5
    assert f'{paired_pme:.3f}'==f'{base:.3f}'
    label(e,37.3,.81,f'147³ PME   {base:.3f} on H100 and H200',PME,ha='left',size=7.4)
    f.set(ylim=(1.486,1.647),yticks=[1.50,1.55,1.60],
          yticklabels=['1.50','1.55','1.60'],ylabel='Throughput ratio')
    for r in results:
        n=r['ESP_grid']
        value=r['speedup']
        peak=r['ESP_max_joint']*1.e5
        color=ALT if not r['target_pass'] else ESP
        symbol='s' if r['target_pass'] else 'D'
        face=color if r['frame_upper']<1. else 'white'
        e.plot(n,peak,ls='none',marker=symbol,ms=4.65,mew=.95,mfc=face,color=color)
        f.errorbar(n,value,yerr=[[value-r['paired_min']],[r['paired_max']-value]],
                   fmt=symbol,ms=4.65,mew=.95,color=color,mfc=face,lw=.93,capsize=2.55)
        if n in (60,80):
            label(e,n,peak,f'{peak:.3f}',color,dy=11 if n==60 else -10,size=7.6)
            label(f,n,r['paired_min'],f'{value:.3f}',color,dy=-10,size=7.6)
    key(fig,[Line2D([],[],marker=m,ms=4.55,ls='none',mfc=fill,mew=.93,color=col,label=txt)
             for m,col,fill,txt in [('D',ALT,'white','Above target'),
                                    ('s',ESP,'white','Meets target, above PME'),
                                    ('s',ESP,ESP,'Lower joint error than PME')]],y=105.5)
    # Verify when the dipole ratio is also the joint ratio before sharing a row.
    import fixed_split
    measured=list(fixed_split.outputs(fixed_split.archived()))
    assert len(measured)==150
    shared=list(fixed_split.joint_ratios(measured))
    assert len(shared)==75 and all(r['joint_ratio']==r['dipole_ratio'] for r in shared)
    fig.text(.017,1-156.4/height,'80³ in A-21k   ·   CPU, 25 frames',
             va='center',ha='left',fontsize=7.9,color=INK)
    styles=[('gaussian_spline',PME,'o','Gaussian, spline'),
            ('prolate_spline',TEAL,'^','Prolate, spline'),
            ('prolate_fitted',ESP,'s','Prolate, fitted')]
    fig.legend(handles=[Line2D([],[],color=col,marker=sym,ls='none',ms=4.6,label=txt,
                               mfc=col if sym=='s' else 'white') for op,col,sym,txt in styles],
               bbox_to_anchor=(.974,1-156.4/height),loc='center right',ncol=3,
               handlelength=1,columnspacing=1.4,fontsize=7.65)
    for j,ttl in enumerate(['Gaussian and prolate splits with the same spline','Windows at fixed prolate split (expanded scale)']):
        ax=panel(fig,'gh'[j],ttl,24+j*88,166.5,61.5,19,21)
        ax.set(yticks=[0,1],yticklabels=['Multipole\nforce','Dipole\n= joint'],
               ylim=(1.52,-.52),xlim=(.71,2.65) if not j else (.885,1.083),
               xticks=[1,1.5,2,2.5] if not j else [.90,.95,1.,1.05],
               xticklabels=['1','1.5','2','2.5'] if not j else ['0.90','0.95','1','1.05'],
               xlabel='Error relative to 147³ PME' if not j else 'Error relative to 147³ PME (triangles from g)')
        guides(ax,'x',1)
        for i,metric in enumerate(['force','dipole']):
            for t,(op,col,sym,_) in enumerate(styles[j:j+2]):
                arr=[v['ratio'] for v in measured if v['output']==metric and v['operator']==op]
                assert len(arr)==25
                lo,med,hi=np.percentile(arr,[0,50,100])
                y=i+(t-.5)*.434
                ax.errorbar(med,y,xerr=[[med-lo],[hi-med]],fmt=sym,ms=4.1,
                            mfc=col if sym=='s' else 'white',color=col,mew=.93,lw=1,capsize=2.2)
                left=(not t if not j else t!=i)
                label(ax,lo if left else hi,y,f'{med:.3f}',col,
                      dx=-5 if left else 5,ha='right' if left else 'left',size=7.7)
    return fig

def validation(_):
    """The benchmark output checks and individual fixed-cutoff comparisons."""
    from rigid_water import rigid
    import fixed_grid
    import fixed_grid_replay
    import fixed_grid_screen
    fig=canvas(124)
    titles=['Joint error in water','Total force error in water',
            'GPU errors relative to 147³ PME','CPU errors relative to 147³ PME']
    a,b,c,d=[panel(fig,le,t,24+88*(i%2),15+60*(i//2),61.5,37,21)
              for i,(le,t) in enumerate(zip('abcd',titles))]
    method_key(fig,y=3.3)
    trans=max(r['molecular_force'] for r in rigid() if r['method']=='ESP')*1e4
    systems=[case for case in SETS if case!='L1']
    grid80,=[r for r in fixed_grid.stats() if r['ESP_grid']==80]
    for ii,ax in enumerate([a,b]):
        for j,(m,col,mk) in enumerate(METHODS):
            values=[err(case,m) for case in systems]
            worst=[(q['total_force'] if ii else max(q[key] for key in MET))*1e4 for q in values]
            worst.insert(2,1.e4*grid80[m+('_max_total' if ii else '_max_joint')])
            ax.plot(worst,np.arange(7)+(j-.5)*.46,ls='none',marker=mk,ms=4.0,mew=.85,
                    mfc=col if j else 'white',label=m,color=col)
        ax.set(ylim=(7.89,-.66),xlim=(0,1.56),yticks=[*range(7),7.42],
               yticklabels=['A-2k','A-21k, 60³','A-21k, 80³','A-171k','H-21k','H-171k','H-1375k*','H-21k net force' if ii else ''],
               xticks=[0,.5,1,1.5],xticklabels=['0','0.5','1','1.5'],
               xlabel='Peak error / target')
        ax.tick_params(axis='y',labelsize=7.55)
        ax.hlines([3.5,6.65],0,1.56,lw=.6,color=GRID)
        guides(ax,'x',1)
    label(a,.045,7.4,'All joint errors below target',TEAL,ha='left',size=7.5)
    b.plot(trans,7.39,'s',color=ESP,ms=4.4)
    label(b,.04,7.39,'PME unavailable',PME,ha='left',size=7.4)
    label(b,trans,7.39,f'{trans:.2f}',ESP,dx=-7,ha='right',size=7.5)
    keys=[('72³ joint','^',TEAL,'white'),('80³ joint','s',ESP,ESP),('80³ force','o',INK,'white')]
    key(fig,[Line2D([],[],ls='none',label=lab,marker=mk,color=col,mfc=fill,ms=4.25,mew=.85)
             for lab,mk,col,fill in keys],y=62.2)
    c.set(xlim=(14.4,19.6),xticks=range(15,20),xlabel='Screening frame',
          ylim=(.735,1.35),yticks=[.8,.9,1,1.1,1.2,1.3],ylabel='Error ratio (ESP / PME)')
    d.set(xlim=(-.95,25.03),xticks=[2,14.5],xticklabels=['Screening\n0.90 nm','Later frames\n1.20 nm'],
          ylim=(.88,1.135),yticks=[.9,.95,1,1.05,1.1],yticklabels=['0.90','0.95','1.00','1.05','1.10'],
          ylabel='Error ratio (ESP / PME)')
    for ax in (c,d): guides(ax,'y',1)
    d.axvline(4.5,color=GRID,lw=.7)
    bounds=list(fixed_grid.paired_bounds())
    first=fixed_grid_screen.archived()
    later=fixed_grid_replay.archived()
    def get(tab,n,ref,component):
        records=[v for v in tab if int(v['N'])==n]
        paired=np.array([[float(v[k+'_'+ref]) for k in ('force','dipole')] for v in records])
        return paired[:,0] if component=='force' else paired.max(axis=1)
    for j,(lab,mk,col,fill) in enumerate(keys):
        n=72 if j==0 else 80
        metric='force' if j==2 else 'joint'
        per=[v for v in bounds if v['ESP_grid']==n]
        x=np.array([v['frame'] for v in per])+.243*(j-1)
        cols=['force_ratio','force_ratio_lower','force_ratio_upper'] if j==2 else ['error_ratio','ratio_lower','ratio_upper']
        v,lo,hi=np.array([[r[k] for r in per] for k in cols])
        c.errorbar(x,v,yerr=[v-lo,hi-v],fmt=mk,ms=4.15,mew=.85,mfc=fill,
                   capsize=2.05,color=col,lw=.89)
        for start,tab,ref in [(0,first,'cpu'),(5,later,'common')]:
            v=get(tab,n,ref,metric)/get(tab,147,ref,metric)
            d.plot(start+np.arange(len(v)),v,color=col,mfc=fill,ls='none',marker=mk,ms=3.5,mew=.77)
    label(c,17,1.302,'Bars show reference refinement only',INK,size=7.4)
    label(c,17,.776,'One GPU result per ESP grid and frame',MUTED,size=7.15)
    label(d,2,1.103,'5 frames',MUTED,size=7.15)
    label(d,14.5,1.103,'20 frames',MUTED,size=7.15)
    return fig

def load(name):
    with (DIR.parent/name).open() as f: return list(csv.DictReader(f))
def select(tab,**keys):
    return [x for x in tab if all(x[k]==v for k,v in keys.items())]
def one(tab,**keys):
    x,=select(tab,**keys)
    return x
def array(tab,f):
    return np.array([float(x[f]) for x in tab])
def distribution(c):
    rows=select(load(('hippo_p5/' if c.startswith('H') else '')+'water_rdf.csv'),case=c,method='PME')
    other=select(read('water_rdf_c5'),case=c,method='ESP')
    np.testing.assert_allclose(array(rows,'r_nm'),array(other,'r_nm'))
    return array(rows,'r_nm'),array(other,'gOO')-array(rows,'gOO')
def diffusion(c):
    pairs=select(read('diffusion_pairs_c5'),case=c)
    return array(pairs,'D_ESP_1e-5cm2_s')-array(pairs,'D_PME_1e-5cm2_s')
def quality():
    from diffusion_replay import paired_interval
    from energy_windows import summary
    fig=canvas(174)
    titles=['AMOEBA energy drift with 147³ PME and 60³ ESP','Rigid HIPPO energy drift','AMOEBA drift across all start times',
            'HIPPO drift across all start times','O–O distribution, one 2 ns NPT pair per model','Diffusion, five 2 ns NVE pairs per model']
    a,b,u,v,c,d=[panel(fig,le,title,21+i%2*88,10+i//2*57,65,34,18)
                 for i,(le,title) in enumerate(zip('abcdef',titles))]
    fig.text(.5,1-57.18/174,
             'One 50 ns trajectory per method and model       Shading spans the minimum and maximum over overlapping windows',
             size=7.6,ha='center',va='center',color=INK)
    stats=list(summary())
    abs_drift={}
    for arm,t,y,s,fit in energy():
        abs_drift[arm]=abs(s)
        ax=a if arm.startswith('A') else b
        col=PME if arm.endswith('PME') else ESP
        ax.plot(t[::50],y[::50],lw=.54,color=col,alpha=.56)
        ax.plot(t[::50],fit[::50],lw=1.2,color=col,ls='--' if col==PME else '-',
                label=arm[2:]+'  '+f'{s:+.4f}'.replace('-','−'))
        axis=u if arm.startswith('A') else v
        vals=[r for r in stats if r['arm']==arm and r['ns']>=5]
        lengths=np.array([r['ns'] for r in vals])
        lower,median,upper=[np.array([r[k] for r in vals]) for k in ('min_abs','median_abs','max_abs')]
        assert len(vals)==46 and abs(median[-1]-abs(s))<1.e-10
        left=col==PME
        axis.fill_between(lengths,lower,upper,color=col,lw=0,alpha=.205 if left else .135)
        axis.plot(lengths,lower,color=col,lw=.67,alpha=.75)
        axis.plot(lengths,upper,color=col,lw=.67,alpha=.75)
        axis.plot(lengths,median,color=col,lw=1.35,ls=(0,(3.5,1.75)) if left else '-',label=arm[2:])
        assert np.isclose(lower[-1],upper[-1])
        if axis==v:
            axis.plot([lengths[-1]],[median[-1]],'o' if left else 's',ms=3.7,mew=.88,color=col,
                      mfc='white' if left else col)
    for ax in (a,b):
        ax.set(xlim=(0,50),xticks=np.arange(0,51,10),xlabel='NVE time (ns)',ylabel='ΔE per atom (J mol$^{-1}$)')
        legend(ax)
    a.set(ylim=(-4,38),yticks=[0,10,20,30])
    b.set(ylim=(-1,4.3),yticks=[-1,0,1,2,3,4])
    for ax in (u,v):
        ax.set(xticks=[5,10,20,30,40,50],xlim=(4,51.15),
               xlabel='Length of fitted interval (ns)',ylabel='|Drift| per atom (J mol$^{-1}$ ns$^{-1}$)')
        legend(ax,'upper right',2)
    u.set(ylim=(-.05,1.23),yticks=[0,.3,.6,.9,1.2])
    v.set(ylim=(-.007,.187),yticks=[0,.05,.1,.15],yticklabels=['0','0.05','0.10','0.15'])
    v.axvline(14,ymin=.07,ymax=.81,color=MUTED,ls=(0,(2.5,2.5)),lw=.7)
    label(v,14,.158,'14 ns',MUTED,size=7.2)
    for ax,model,x,y in [(u,'A',37,.258),(v,'H',37,.121)]:
        ratio=abs_drift[model+'_ESP']/abs_drift[model+'_PME']
        label(ax,x,y,f'50 ns   ESP / PME = {ratio:.3f}',INK,size=7.5)
    guides(c)
    guides(d)
    for k,((name,col,mk),case) in enumerate(zip(models,['A-21k','H-21k'])):
        r,g=distribution(case)
        c.plot(r[r>=.2],1000*g[r>=.2],color=col,lw=1.05,ls='-' if k==0 else (0,(3,1.3)),label=name)
        z=diffusion(case)*1000
        conf=paired_interval(z)
        mu=conf['mean']
        half=conf['upper95']-mu
        d.plot(k+np.linspace(-.30,.055,5),z,marker=mk,ms=4.25,ls='none',color=col,mfc='white')
        d.errorbar(k+.24,mu,yerr=half,capsize=3.5,lw=1.15,fmt=mk,color=col,ms=4.7)
        label(d,k+.30,mu,f'{mu:+.1f}'.replace('-','−'),col,ha='left',size=7.6,dy=-5.8 if not k else 0)
    c.set(xlim=(.2,1.2),xticks=np.arange(.2,1.21,.2),xlabel='O–O distance (nm)',ylabel='1,000 × Δg'+'$_{\\rm OO}$')
    legend(c,'upper right')
    d.set(xlim=(-.53,1.56),xticks=[0,1],xticklabels=['AMOEBA (293.1 K)','HIPPO (299.4 K)'],ylim=(-30,38),
          ylabel='ΔD ($10^{-12}$ m$^2$ s$^{-1}$)',yticks=[-20,-10,0,10,20,30])
    label(d,.525,33.6,'Open symbols show pairs. Bars give 95% CIs.',INK,size=7.35)
    return fig
def appblocks():
    raw=read('l1_protein_c5')
    for metric in ('rmsd_nm','rg_nm','native_contact_fraction_Q'):
        for m,clr,_ in METHODS:
            for j in range(3):
                name='replica'+str(j)
                tab=select(raw,method=m,replica=name)
                t=array(tab,'time_ns')
                v=array(tab,metric)
                assert len(v)==2001
                np.testing.assert_allclose(v[t>=5].mean(),R['l1_protein'][m+'/'+name][metric]['mean_5_20ns'])
                # Half-open 0.5 ns bins with the final endpoint included.
                block=[np.mean(v[(t>=u)&(t<u+.5 if u<19.5 else t<=20)]) for u in np.arange(0,20,.5)]
                yield metric,m,j,clr,np.arange(.25,20,.5),block
def protein_weights():
    """Share of squared reference multipole force, for the existing 0.7 nm benchmark."""
    rows=[r for r in read('static_frames') if r['case']=='L1' and r['metric']==MET[0]]
    assert len(rows)==40
    for frame in range(15,20):
        selection=[r for r in rows if int(r['frame'])==frame]
        values={}
        counts={}
        for g in ('system','ions','water','protein'):
            vectors=[r for r in selection if r['group']==g]
            assert {v['method'] for v in vectors}=={'PME','ESP'}
            counts[g],={int(v['count']) for v in vectors}
            values[g],={int(v['count'])*float(v['reference_rms'])**2 for v in vectors}
        assert counts['system']==sum(counts[g] for g in ('ions','water','protein'))==34255
        assert np.isclose(values['system'],sum(values[g] for g in ('ions','water','protein')),rtol=1e-10)
        yield dict(frame=frame,rc_nm=.70,n_protein=counts['protein'],n_all=counts['system'],
                   protein_n_rms2=values['protein'],system_n_rms2=values['system'],
                   percent=100*values['protein']/values['system'])
def application():
    from cutoff_analysis import solution
    height=175
    fig=canvas(height)
    a,b,c=[panel(fig,l,title,18+i*59,11,41.5,42,14)
             for i,(l,title) in enumerate(zip('abc',['Throughput in 1EZG solution','PME / ESP cutoffs (nm)','Whole solution, 34,255 atoms']))]
    a.set(xticks=[0,1],xticklabels=['0.7','0.9'],xlim=(-.36,1.36),xlabel='Cutoff (nm)',
          yticks=[5,10,15,20,25],ylim=(4,30),ylabel='Throughput (ns/day)')
    for m,clr,mk in METHODS:
        r=[v for v in solution() if v['method']==m and v['in_6a']]
        t=np.array([v['ns_day'] for v in r])
        span=np.array([[v['ns_day']-v['min_ns_day'] for v in r],[v['max_ns_day']-v['ns_day'] for v in r]])
        a.errorbar([0,1],t,yerr=span,fmt=mk,ls='-' if m=='ESP' else (0,(3,2)),color=clr,ms=4.4,lw=1.1,
                   capsize=2.5,mew=1,mfc=clr if m=='ESP' else 'white')
        for j,v in enumerate(t):label(a,j,v,f'{v:.2f}',clr,dy=9.8 if m=='ESP' else -9,size=7.7)
        label(a,.5,t.mean(),m,clr,dy=-11 if m=='ESP' else 11,size=8.1)
    b.set(xlim=(.85,3.59),xticks=[1,1.5,2,2.5,3,3.5],xticklabels=['1','1.5','2','2.5','3','3.5'],
          xlabel='PME time / ESP time',ylim=(3.46,-.70),yticks=range(4),yticklabels=['0.7 / 0.7','0.9 / 0.7','0.7 / 0.9','0.9 / 0.9'])
    guides(b,'x',1)
    b.axhline(2.5,color=GRID,lw=.65)
    label(b,2.23,3,'No paired timing',MUTED,size=7.7)
    for i,case in enumerate(['L1','L1-pme0.9','L1-c0.9']):
        r=matched_results(case)
        y=r['ratio_all']
        b.plot([1,y],[i,i],lw=.72,color=GRID,zorder=1)
        b.plot([r['min_pair'],r['max_pair']],[i,i],lw=1.1,ms=7.9,mew=.87,marker='|',color=PME)
        b.plot(y,i,'s',mew=.5,ms=4.45,mec='white',color=ESP)
        label(b,y,i,f'{y:.2f}×',ESP,dy=10,size=8.1)
        label(b,1.10,i,'Same ref.' if i==0 else 'Own refs.',MUTED,dy=10,ha='left',size=7.1)
        if i==1:label(b,2.54,1,'Fastest for\nwhole box',PME,ha='left',size=7.16)
    channels=[(MET[0],ESP,'o','Multipole'),(MET[1],ALT,'^','Direct μ'),('total_force',PME,'s','Total')]
    for j,(m,case) in enumerate([('PME','L1'),('ESP','L1'),('PME','L1-c0.9'),('ESP','L1-c0.9')]):
        for k,(field,col,mk,title) in enumerate(channels):
            row=sub(case,m,field)*1e5
            y=j+(k-1)*.225
            c.hlines(y,row.min(),row.max(),lw=1.05,color=col)
            c.plot(row.min(),y,'|',color=col,ms=3.2)
            c.plot(row.max(),y,mk,color=col,ms=4.05,mew=.85,mfc=col if k<2 else 'white',label=title if not j else None)
    c.set(xlim=(0,10.48),xticks=np.arange(0,11,2),xlabel='Relative RMS error (×$10^{-5}$)',ylim=(4.84,-1.12),
          yticks=range(4),yticklabels=['PME 0.7','ESP 0.7','PME 0.9','ESP 0.9'])
    c.axhline(1.5,lw=.58,color=GRID)
    c.legend(loc='upper center',ncol=3,handlelength=.9,handletextpad=.29,columnspacing=.72,borderaxespad=.22,fontsize=7.1)
    c.axvline(10,ymin=.21,ymax=.86,lw=.77,color=PME,ls=(0,(3,2)))
    c.axhline(3.56,color=GRID,lw=.6)
    fraction=np.mean([r['percent'] for r in protein_weights()])
    label(c,5.25,3.93,'Only direct dipoles recorded',INK,size=7.20)
    label(c,.32,4.48,f'0.7 nm  Protein {fraction:.2f}% of',INK,ha='left',size=7.18)
    label(c,10.18,4.48,r'$\|F_{\rm mult}\|^2$',INK,ha='right',size=8.0)
    handles=[Line2D([],[],color=c,label=m,lw=1.15,ls='-' if m=='ESP' else (0,(3,1.3))) for m,c,_ in METHODS]
    fig.text(.517,1-70/height,'Trajectories at 0.7 nm (first row of b)',ha='right',va='center',size=7.85)
    fig.legend(handles=handles,loc='center left',bbox_to_anchor=(.56,1-70/height),ncol=2,handlelength=2.4,fontsize=7.7)
    axes={}
    for i,(le,metric,title,yname) in enumerate(zip('def',['rmsd_nm','rg_nm','native_contact_fraction_Q'],
             ['Backbone displacement','Heavy-atom radius of gyration','Native contacts'],['RMSD (nm)','$R_g$ (nm)','Contact fraction'])):
        ax=panel(fig,le,title,18+i*59,87,41.5,32,14)
        axes[metric]=ax
        ax.axvspan(0,5,color='#E9ECF0',ec='none')
        ax.set(xlim=(0,20),xticks=[0,5,10,15,20],xlabel='NVT time (ns)',ylabel=yname)
    for metric,m,j,clr,x,y in appblocks():
        tagged=m=='ESP' and j==0
        axes[metric].plot(x,y,color=clr,lw=1.05 if tagged else .88,
                          ls='-' if m=='ESP' else (0,(3,1.3)),alpha=1 if tagged else .86,
                          marker='s' if tagged else None,markevery=(2,6),ms=3.1,zorder=4 if tagged else 2)
    from trajectory_audit import leave_one_pair
    omissions=list(leave_one_pair())
    fig.text(.5,1-134.5/height,'Mean difference over 5–20 ns (ESP − PME)   ·   All three pairs or two retained pairs',
             ha='center',va='center',fontsize=7.95,color=INK)
    scales=[('RMSD','Backbone RMSD (nm)',(-.021,.021),[-.02,-.01,0,.01,.02]),
            ('Rg','Radius of gyration (nm)',(-.0065,.0165),[-.005,0,.005,.01,.015]),
            ('Q','Contact fraction',(-.011,.006),[-.01,-.005,0,.005])]
    for i,(metric,title,lim,ticks) in enumerate(scales):
        ax=panel(fig,'ghi'[i],title,18+59*i,146.7,41.5,19.3,14)
        ax.set(ylim=(3.57,-.58),yticks=range(4),yticklabels=['All pairs','Omit 0','Omit 1','Omit 2'],
               xlim=lim,xticks=ticks,xticklabels=[str(v).replace('-','−') for v in ticks])
        guides(ax,'x',0)
        ax.axhline(.5,color=GRID,lw=.65)
        for j,r in enumerate(v for v in omissions if v['metric']==metric):
            assert r['omit_pair']==[None,0,1,2][j]
            mk=['D','s','o','o'][j]
            col=INK if j==0 else ESP
            ax.plot(r['ESP_minus_PME'],j,ls='none',marker=mk,ms=4.1,mew=.97,mec=col,
                    mfc=col if not j else 'white',zorder=3)
    return fig
def coefficient_checks(_):
    from endpoint_test import experiment
    from join_checks import check_windows,check_tables
    from audit_c5 import control_data
    fig=canvas(190)
    titles=['Spectral estimate','Window test on particles','Scalar fits on the same particles',
            'Effect of the induced response','Assignment across polynomial joins','Near field across table nodes',
            'Single mode at the cutoff','Energy change and force work in the full box']
    a,b,joint,reduction,c,d,g,h=[panel(fig,l,title,20+88*(i%2),10+46*(i//2),65,28.25,17)
                         for i,(l,title) in enumerate(zip('abcdefgh',titles))]
    rows=experiment(True)
    for j,(name,clr,mk,lab) in enumerate([('rank',ESP,'s','Rank weighted'),('charge',PME,'o','Charge only')]):
        y=[r['P_all']*1e5 for r in rows if r['fit']==name]
        a.plot([0,1],y,marker=mk,lw=1.15,color=clr,mfc=clr if not j else 'white',ms=4.7,label=lab)
        for i,z in enumerate(y):label(a,i,z,f'{z:.2f}',clr,dx=14 if i else -14,dy=7 if j!=i else -7)
    a.set(xlim=(-.34,1.34),ylim=(6.45,10.64),xticks=[0,1],xticklabels=['Initial','Selected'],yticks=[7,8,9,10],
          xlabel='Assignment window',ylabel=r'All-pair proxy, $P_{\mathrm{all}}$ ($\times10^{-5}$)')
    legend(a,'upper center',2)
    records=list(control_data())
    for j,(metric,clr,mk,desc) in enumerate([('combined_rrms',ESP,'o','Combined force'),('dipole_rrms',ALT,'^','Dipole')]):
        y=[max(z[metric] for z in records[r:r+5])*1e5 for r in (0,5,10)]
        b.plot(range(3),y,marker=mk,ls='none',color=clr,ms=4.8,label=desc)
        for i,z in enumerate(y):label(b,i,z,f'{z:.3f}',clr,dy=9)
    b.set(xlim=(-.42,2.42),ylim=(1.1,7.45),xticks=range(3),yticks=[2,3,4,5,6],
          xticklabels=['Initial\nTable','Selected\nTable','Selected\nAnalytic'],ylabel=r'Maximum error ($\times10^{-5}$)')
    legend(b,'upper center',2)
    static=read('static_particles')
    tags=['$C^4$\nRank','$C^5$\nRank','$C^5$\nCharge']
    for i,name in enumerate(('rank4','rank5','charge5')):
        site=[v for v in static if v['design']==name]
        for j,(field,col,mk,title) in enumerate([('force_RRMS',ESP,'o','Multipole force'),('mu_RRMS',ALT,'^','Dipole')]):
            x=i+(j-.5)*.32
            vals=np.array([float(v[field])*1e5 for v in site])
            joint.plot([x,x],[min(vals),max(vals)],color=col,lw=1.18)
            joint.plot(x,min(vals),'_',color=col,ms=5.1)
            joint.plot(x,max(vals),mk,color=col,ms=4.3,label=title if not i else None)
            label(joint,x,max(vals),f'{max(vals):.2f}',col,dy=8,size=7.5)
        values=np.array([100*float(v['relative_reduction']) for v in site])
        reduction.scatter(i+np.linspace(-.16,.16,5),values,marker='o',s=15,fc='white',ec=ESP,lw=.9,zorder=2)
        reduction.plot([i-.21,i+.21],[values.mean()]*2,color=INK,lw=1.3,solid_capstyle='butt',zorder=1)
    for ax in (joint,reduction):
        ax.set(xlim=(-.48,2.48),xticks=range(3),xticklabels=tags)
        ax.tick_params(axis='x',labelsize=8.05)
    joint.set(ylim=(1.55,2.81),yticks=[1.6,1.8,2,2.2,2.4],ylabel=r'Maximum error ($\times10^{-5}$)')
    reduction.set(ylim=(2.10,3.29),yticks=[2.2,2.4,2.6,2.8,3.0],ylabel='Force error reduction (%)')
    legend(joint,'upper center',2)
    reduction.plot([],[],'o',mfc='white',mec=ESP,ms=4,label='Frame')
    reduction.plot([],[],color=INK,lw=1.3,label='Mean')
    legend(reduction,'upper center',2)
    for ax,src in [(c,check_windows),(d,check_tables)]:
        rows=list(src())
        for channel,color,mk,lbl in [('AMOEBA',ESP,'s','AMOEBA'),('HIPPO C',ALT,'o','HIPPO Coulomb'),('HIPPO D',TEAL,'^','HIPPO dispersion')]:
            selected=[r for r in rows if r['channel']==channel]
            selected=[r for r in selected if r['order']==max(t['order'] for t in selected)]
            ax.plot([round(-np.log2(v['fraction'])) for v in selected],[v['relative'] for v in selected],
                       marker=mk,ms=4.2,lw=1.16,color=color,mfc='white' if mk=='o' else color,label=lbl)
        ax.set(yscale='log',xlim=(2.44,15.56),xticks=[3,5,7,9,11,13,15],
                  xlabel=r'Halvings of a polynomial interval, $j$',ylabel='Relative discrepancy')
        ax.yaxis.set_minor_locator(NullLocator())
    for ax in (c,d):ax.tick_params(axis='y',labelsize=8.15)
    c.set(ylim=(3e-6,1.2),yticks=[1e-5,1e-4,1e-3,1e-2,1e-1,1])
    d.set(ylim=(1.e-11,4e-3),yticks=[1e-11,1e-9,1e-7,1e-5,1e-3])
    c.legend(loc='upper right',handlelength=1.5,fontsize=7.2,labelspacing=.33,borderaxespad=.55)
    import box_work as bw
    raw=bw.check(bw.archived())
    comparison=list(bw.aggregate(raw))
    g.set(xlim=(-815,815),ylim=(-815,815),xticks=[-600,-300,0,300,600],yticks=[-600,-300,0,300,600],
          xlabel='Predicted jump (mJ/mol)',ylabel='Work residual (mJ/mol)')
    g.plot([-760,760],[-760,760],color=MUTED,lw=.8,ls=(0,(3,2)))
    for i,(mk,col) in enumerate([('o',PME),('^',ALT),('s',ESP)]):
        sel=[v for v in raw if v['profile']=='single' and float(v['h_nm'])==bw.HS[i]]
        val=lambda k:np.array([float(v[k]) for v in sel])*1.e6
        g.plot(val('jump'),val('defect'),ls='none',ms=3.7,marker=mk,mfc='white' if not i else col,
               mew=.76,color=col,label=['5 fm','10 fm','20 fm'][i])
    g.legend(loc='upper left',ncol=1,handlelength=.9,handletextpad=.55,borderaxespad=.55,labelspacing=.35)
    h.set(xlim=(-.53,2.53),ylim=(.26,3620),xticks=[0,1,2],xticklabels=['5','10','20'],
          xlabel='Displacement amplitude (fm)',yscale='log',yticks=[1,10,100,1000],
          yticklabels=['1','10','100','1,000'],ylabel='RMS residual (mJ/mol)')
    h.yaxis.set_minor_locator(NullLocator())
    for i,(profile,k,col,mk,name) in enumerate([
            ('single','rms_defect',PME,'o','Single'),('single','rms_remaining',ALT,'^','Single − jump'),
            ('rank4','rms_defect',TEAL,'D',r'$C^4$'),('rank5','rms_defect',ESP,'s',r'$C^5$')]):
        vals=np.array([v[k] for v in comparison if v['profile']==profile])*1.e6
        h.plot(np.arange(3)+([0.,-.155,0.,.155][i]),vals,lw=0,ls='none',color=col,marker=mk,
               mfc='white' if not i else col,mew=.91,ms=4.35,label=name)
    h.legend(loc='upper center',ncol=4,fontsize=8.08,borderaxespad=.32,handlelength=.78,columnspacing=.76,handletextpad=.30)
    return fig

def original_targets(b,c):
    b.set(xlim=(0,1.954),ylim=(6.55,-1.86),yticks=[0,1,2,4,5,6],
          yticklabels=['PME 84³','PME 112³','ESP 54³','PME 147³','ESP 72³','ESP 80³'],
          xticks=[0,.25,.50,.75,1],xticklabels=['0','0.25','0.5','0.75','1'],
          xlabel='Maximum error / target (initial reference)')
    for start,end in [(-.43,2.45),(3.57,6.46)]:
        b.plot([1,1],[start,end],color=MUTED,lw=.72,ls=(0,(2.3,2.3)))
    b.hlines([3,3],[0,.735],[.244,1.952],lw=.6,color=GRID)
    from audit_c5 import screen_data
    allpoints=[r for r in screen_data() if r['study']=='mesh']
    for r,(method,setting) in enumerate([('PME','0.0001'),('PME','3e-05'),('ESP','54'),
                                         ('PME','1e-05'),('ESP','72'),('ESP','80')]):
        row=r+int(r>=3)
        v,metrics=next((t,z) for m,s,t,z in sweep() if m==method and s==setting)
        x,y=[metrics[k]/(1e-4 if r<3 else 1.33e-5) for k in MET]
        b.plot([x,y],[row-.19,row+.19],lw=.75,color='#8997A6')
        for dx,dy,clr,mark,lab in [(x,-.19,ESP,'o','Force'),(y,.19,ALT,'^','Dipole')]:
            b.plot(dx,row+dy,ls='none',color=clr,marker=mark,ms=4.2,
                   label=lab if row==0 else None)
        frame_rows=[u for u in allpoints if u['method']==method and u['ewald_input' if method=='PME' else 'grid']==setting]
        fails=sum(vv[MET[1]+'_lo']>(1e-4 if r<3 else 1.33e-5) for vv in frame_rows)
        possible=sum(vv[MET[1]+'_hi']>(1e-4 if r<3 else 1.33e-5) for vv in frame_rows)
        count=str(fails) if fails==possible else f'{fails}–{possible}'
        label(b,1.376,row,count,ALT if fails else PME,size=7.7)
        label(b,1.933,row,f"{v['mean']:.3f}",ha='right',size=7.7)
    label(b,1.376,-1.12,'Fails / 5',size=7.45)
    label(b,1.933,-1.12,'ms/step',ha='right',size=7.65)
    b.legend(loc='upper left',bbox_to_anchor=(.005,.942),ncol=2,fontsize=7.55,
             handlelength=.78,columnspacing=.75)
    label(b,.968,-1.12,'$10^{-4}$',size=8.0)
    b.text(.483,3,'$1.33\\,×\\,10^{-5}$',fontsize=8.0,ha='center',va='center',
           bbox={'facecolor':'white','edgecolor':'none','pad':1.4})
    # The two curves compare the force and joint tests. The bar adds total force.
    from output_checks import thresholds
    from cutoff_analysis import floor
    raw=[r for r in thresholds() if 1.30e-5<=r['tau']<=1.45e-4]
    cut=[r['tau'] for r in raw]
    xx=np.array(cut)*1e5
    choice=np.array([[r['ratio_'+name] if r['ratio_'+name] is not None else np.nan
                      for name in ('force','joint','all')] for r in raw])
    c.set(xscale='log',xlim=(1.28,14.5),ylim=(.616,1.835),xticks=[1.33,2,3,5.36940178943,7,10,14],
          xticklabels=['1.33','2','3','5.37','7','10','14'],yticks=[1,1.2,1.4,1.6],
          xlabel='Allowed relative RMS error (×$10^{-5}$)',ylabel='PME time / ESP time')
    c.xaxis.set_minor_locator(NullLocator())
    end=floor()*1e5
    for left,right,msg,col in [(1.30,end,'No pair passes all three','#E7EAED'),(end,14.5,'At least one pair','#D1EAE4')]:
        c.fill_between([left,right],.646,.772,color=col,lw=0)
        label(c,(left*right)**.5,.708,msg,INK,size=7.15)
    for j,(clr,mk,description) in enumerate([(ESP,'o','Force'),(TEAL,'s','Force + dipole')]):
        for i in range(len(xx)-1):
            same=choice[i,0]==choice[i,1]
            if not (same and j):
                c.plot(xx[i:i+2],[choice[i,j]]*2,color=PME if same else clr,lw=1.35,
                       ls='-' if same or j==0 else (0,(3,1.4)),solid_capstyle='butt')
            if choice[i,j]!=choice[i+1,j]:
                c.plot([xx[i+1]]*2,choice[i:i+2,j],color=clr,lw=1.22)
        for i,targ in enumerate([1.33e-5,1e-4]):
            y=choice[cut.index(targ),j]
            x=targ*1e5
            c.plot(x,y,mk,ms=4.45 if i else 2.9,mew=.35,mec='white',color=clr,zorder=4,label=description if i else None)
            pos=(8.47,1.26 if j else .872) if i else (1.97,1.365 if j else 1.739)
            c.annotate(f'{y:.3f}×',(x,y),xytext=pos,color=clr,fontsize=7.7,
                ha='center',va='center',arrowprops=dict(arrowstyle='-',color=clr,lw=.65,shrinkB=3.3))
    c.plot([],[],lw=1.35,color=PME,label='Same choice')
    c.legend(loc='upper right',fontsize=7.3,labelspacing=.19,borderaxespad=.18,handlelength=.95,handletextpad=.4)

def decisions(_):
    from audit_c5 import output_changes,screen_data,omissions,anchored_choices
    fig=canvas(195)
    titles=['PME, six input tolerances','ESP, seven mesh sizes',
            'Change on tightening the solver','Timing sensitivity in A-21k',
            'Settings near the two targets','Effect of the error criterion',
            'Two splits with the same five-point spline','Two windows with the same prolate split']
    a,b,c,d,e,f,g,h=[panel(fig,le,title,21+i%2*88,16.5+i//2*45.1,65,27.9,18)
               for i,(le,title) in enumerate(zip('abcdefgh',titles))]
    original_targets(e,f)
    raw=list(screen_data())
    cols=[('affected_force',ESP,'o','Multipole force'),('induced_dipoles',ALT,'^','Direct-channel dipole'),
          ('total_force',PME,'s','Total force')]
    key(fig,[Line2D([],[],color=color,ms=4.4,marker=mk,mfc='white' if mk=='s' else color,label=label0,lw=1.0)
             for metric,color,mk,label0 in cols])
    for ax,method in [(a,'PME'),(b,'ESP')]:
        x=[r for r in raw if r['study']=='mesh' and r['method']==method]
        meshes=sorted(set(int(v['grid']) for v in x))
        for j,(metric,clr,mk,desc) in enumerate(cols):
            z=[max(r[metric] for r in x if int(r['grid'])==g)*1e5 for g in meshes]
            ax.plot(np.arange(len(z)),z,marker=mk,ms=4.3,lw=1.10,color=clr,mfc='white' if j==2 else clr)
        for v in [1.33,10]:
            ax.axhline(v,xmax=.94,color=MUTED,lw=.74,ls=(0,(2,2)),zorder=1)
            label(ax,len(meshes)-.62,v,f'{v:g}',MUTED,ha='left',size=7.5,dx=4)
        ax.set(xlim=(-.26,len(meshes)-.53),yscale='log',ylim=(.21,136),xticks=np.arange(len(meshes)),
               xticklabels=meshes,yticks=[.3,1,3,10,30,100],yticklabels=['0.3','1','3','10','30','100'],
               xlabel='Grid points per dimension',ylabel=r'Maximum error ($\times10^{-5}$)')
        ax.yaxis.set_minor_locator(NullLocator())
    stats=list(output_changes())
    for i,(system,meth) in enumerate([('A-21k','PME'),('A-21k','ESP'),('L1','PME'),('L1','ESP')]):
        data=[v for v in stats if (v['case'],v['method'])==(system,meth)]
        for j,(metric,clr) in enumerate([('force',ESP),('dipole',ALT)]):
            lo=min(v[metric+'_lower'] for v in data)*1e5
            hi=max(v[metric+'_upper'] for v in data)*1e5
            c.plot([lo,hi],[i,i],lw=2.0,solid_capstyle='butt',color=clr,label=('Multipole force' if j==0 else 'Dipole') if i==0 else None)
    c.set(xlim=(0,18),ylim=(3.65,-1.19),yticks=range(4),yticklabels=['A-21k PME','A-21k ESP','1EZG PME','1EZG ESP'],
          xticks=[0,4,8,12,16],xlabel=r'Bounds on the relative change ($\times10^{-5}$)')
    legend(c,'upper center',2)
    d.axvline(0,color=PME,lw=.76,ls=(0,(2,2)),ymax=.80)
    for i,tau in enumerate([1e-4,1.33e-5]):
        for j,(row,base,normalized) in enumerate(zip(omissions(tau),scan_choices(tau),anchored_choices(tau))):
            y=i*2+j
            z=lambda q:100*(q/base[-1]-1)
            d.plot([z(row['low']),z(row['high'])],[y]*2,color=PME,marker='|',ms=5,lw=1.2,label='Deletion range' if y==0 else None)
            d.plot(z(normalized['ratio']),y,'o',color=ESP,ms=4.25,label='Normalized' if y==0 else None)
            label(d,1.463,y,f'{base[-1]:.3f}×',ha='right',size=7.8)
    d.set(yticks=range(4),yticklabels=['Force','Joint','Force','Joint'],xlim=(-1.62,1.56),ylim=(3.65,-1.36),
          xticks=[-1,-.5,0,.5,1],xticklabels=['−1','−0.5','0','0.5','1'],xlabel='Change in speedup (%)')
    d.axhline(1.5,color=GRID,lw=.7)
    label(d,-1.223,.5,r'$10^{-4}$',size=8.0)
    label(d,-1.188,2.5,r'$1.33\times10^{-5}$',size=8.0)
    label(d,1.458,-.89,'Raw',ha='right',size=7.6)
    d.legend(loc='upper left',ncol=2,fontsize=7.45,handlelength=1.35,columnspacing=1.1,borderaxespad=.43)
    import fixed_split as fs
    from paired_checks import window_pairs
    pairs=list(window_pairs())
    contrast=list(fs.pairs(fs.archived()))
    g.set(xscale='log',xlim=(.74,7.2),xticks=[.8,1,1.5,2,3,4,6],
          xticklabels=['0.8','1','1.5','2','3','4','6'],
          yticks=[0,1],yticklabels=['60³','80³'],ylim=(1.53,-.96),ylabel='Grid')
    g.xaxis.set_minor_locator(NullLocator())
    h.set(xlim=(.75,2.12),xticks=[.8,1,1.2,1.4,1.6,1.8,2],
          yticks=[0,1,2],yticklabels=['60³','72³','80³'],ylim=(2.54,-1.07),ylabel='Grid')
    for ax,items,grid,step,keys in [
        (g,contrast,[60,80],.38,[('gaussian_over_original',PME,'o','Gaussian'),
                            ('prolate_over_original',TEAL,'^','Prolate')]),
        (h,pairs,[60,72,80],.40,[('spline_ratio',TEAL,'^','Five-point spline'),
                            ('fitted_ratio',ESP,'s','Fitted window')])]:
        ax.set_xlabel('Joint error relative to 147³ PME')
        ax.axvline(1,ymax=.765,color=MUTED,lw=.76,ls=(0,(3.6,2.5)))
        for i,n in enumerate(grid):
            group=[v for v in items if v['N']==n]
            assert len(group)==25
            for j,(name,col,sym,desc) in enumerate(keys):
                pts=[v[name] for v in group]
                mid=np.median(pts)
                pos=i+(j-.5)*step
                ax.errorbar(mid,pos,xerr=[[mid-min(pts)],[max(pts)-mid]],fmt=sym,
                            mfc=col if col==ESP else 'white',mew=.85,ms=4.0,capsize=1.8,lw=.93,
                            color=col,label=desc if i==0 else None)
                if ax==g:
                    label(ax,mid,pos,f'{mid:.3f}',col,dx=-8 if mid>4 else 9,ha='right' if mid>4 else 'left',size=7.45)
        ax.legend(loc='upper center',ncol=2,fontsize=7.28,handlelength=1.32,columnspacing=1.55,
                  borderaxespad=.12,handletextpad=.55)
    return fig

def trial_selection(_):
    from seven_cutoffs import maxima,screened,rows,only
    fig=canvas(165)
    titles=['All 112 A-21k settings','Three ESP settings at a tighter target',
            'PME pilot timings','ESP pilot timings','Effect of the candidate set','Narrower stencils on new configurations']
    a,b,c,d,e,f=[panel(fig,l,t,21+88*(i%2),10.6+53*(i//2),65,34,18)
                 for i,(l,t) in enumerate(zip('abcdef',titles))]
    fkey,dkey=('within_'+k for k in MET)
    tick=[.05,.1,.25,.5,1,2,5,10]
    tickstr=['0.05','0.1','0.25','0.5','1','2','5','10']
    a.set(xscale='log',yscale='log',xlim=(.044,11.5),ylim=(.044,11.5),xticks=tick,yticks=tick,
          xticklabels=tickstr,yticklabels=tickstr,xlabel='Force error / $10^{-4}$',ylabel='Dipole error / $10^{-4}$')
    a.xaxis.set_minor_locator(NullLocator())
    a.yaxis.set_minor_locator(NullLocator())
    for q in (a,b):
        for axis in ('x','y'):guides(q,axis,1 if q==a else 7.5)
    for m,col,mk in METHODS:
        v=[p for p in maxima() if p['method']==m]
        a.plot([t[fkey]*1e4 for t in v],[t[dkey]*1e4 for t in v],ms=3.7,mew=.82,ls='none',
              marker=mk,color=col,mfc='white' if m=='PME' else col,label=m)
    a.legend(loc='lower right',handlelength=1.1,borderaxespad=.65)
    data=list(maxima())
    for x,y,fx,dy,text in [(.062,8.35,True,False,'Dipole fails'),(1.215,8.35,False,False,'Both fail'),
                           (.185,.085,True,True,'Both pass'),(1.40,.565,False,True,'Force fails')]:
        count=sum(((r[fkey]<=1.e-4),(r[dkey]<=1.e-4))==(fx,dy) for r in data)
        label(a,x,y,f'{text}  {count}',ha='left',size=7.25)
    b.set(xlim=(5.95,8.30),ylim=(5.95,8.12),xticks=[6,6.5,7,7.5,8],yticks=[6,6.5,7,7.5,8],
          xticklabels=[6,6.5,7,7.5,8],yticklabels=[6,6.5,7,7.5,8],
          xlabel='Force error (×$10^{-5}$)',ylabel='Dipole error (×$10^{-5}$)')
    b.fill_between([5.95,7.5],5.95,7.5,color='#E3F2EF',lw=0,zorder=0)
    for r,n,offset in [(7,70,(0,12)),(8,56,(0,11)),(6,96,(17,12))]:
        p=next(t for t in data if (t['method'],t['rc_nm'],t['N'])==('ESP',r/10,n))
        x,y=p[fkey]*1.e5,p[dkey]*1.e5
        col=TEAL if max(x,y)<=7.5 else ALT
        b.plot(x,y,marker='s',ms=4.4,ls='none',color=col)
        label(b,x,y,f'{r/10:.1f} nm, {n}³',col,dx=offset[0],dy=offset[1],size=7.5)
    label(b,6.12,6.21,'Both pass',TEAL,ha='left',size=7.55)
    for ax,(m,col,mk) in zip([c,d],METHODS):
        for r in range(6,13):
            tests=sorted((tuple(v['k']),v['ms']) for v in rows('timing','pilot') if v['k'][:2]==[m,r])
            best=min(tests,key=lambda t:t[1])
            assert list(best[0]) in only('finalists')['settings']
            xx=np.linspace(r-.30,r+.30,len(tests))
            for x,(k,y) in zip(xx,tests):
                use=k==best[0]
                ax.plot(x,y,marker=mk,ms=4.65 if use else 2.95,mew=.85,ls='none',
                        color=col if use else '#778899',mfc=col if use else 'white',zorder=4 if use else 2)
                if use:label(ax,x,y,str(k[2]),col,dy=-9.5,size=7.55)
        ax.set(xlim=(5.46,12.54),ylim=(3.37,10.72),xticks=range(6,13),xticklabels=[f'{v/10:.1f}' for v in range(6,13)],
               yticks=[4,5,6,7,8,9,10],xlabel='Electrostatic cutoff (nm)',ylabel='Pilot step time (ms)')
        ax.plot([],[],marker=mk,ls='none',color=col,label='Chosen grid')
        ax.plot([],[],marker=mk,ls='none',color='#778899',mfc='white',label='Other grids')
        ax.legend(loc='upper center',ncol=2,fontsize=7.4,borderaxespad=.42,handlelength=1.14)
    from seven_cutoffs import pilot_sensitivity
    choices=list(pilot_sensitivity())
    guides(e,'y',1.)
    for j,(n,kind,colour,mk,legend) in enumerate([(83,'pilot',ESP,'o','83 pilots'),
                                (14,'pilot',ALT,'^','14 pilots'),(14,'formal mean',PME,'s','14 means')]):
        ps=sorted((p['target']*1e5,p['ratio']) for p in choices if p['n']==n and p['measurement']==kind
                  and p['ratio'] and p['target']>=.00004)
        x,y=np.array(ps).T
        e.plot(x+(j-1)*.135,y,ls='none',color=colour,ms=4.15,marker=mk,mew=.88,mfc=colour if j==0 else 'white',label=legend)
    e.set(xlim=(3.62,10.40),xticks=range(4,11),ylim=(.88,1.36),yticks=[.9,1,1.1,1.2,1.3],
          xlabel='Joint target (×$10^{-5}$)',ylabel='PME time / ESP time')
    e.legend(loc='upper center',ncol=3,fontsize=7.10,borderaxespad=.48,handlelength=.8,columnspacing=1.05)
    val=read('assignment_validation')
    guides(f,'y',1)
    f.axvline(1.5,color=GRID,lw=.65)
    f.set(xlim=(-.55,3.55),ylim=(.45,1.34),yticks=[.5,.6,.7,.8,.9,1,1.1,1.2],
          xticks=range(4),xticklabels=['5','4','5','4'],xlabel='Induced–induced stencil width',
          ylabel='Maximum error / $10^{-4}$')
    for j,(k,col,mk,txt) in enumerate([('multipole_force',ESP,'o','Force'),('dipole',ALT,'^','Dipole')]):
        values=[]
        for grid in [90,96]:
            for mode in ['P5','P4_mutual']:
                v=[float(r[k]) for r in val if r['N']==str(grid) and r['assignment']==mode and r['seed']]
                assert len(v)==10
                values.append(max(v)*1e4)
        f.plot(np.arange(4)+(j-.5)*.25,values,color=col,marker=mk,ms=4.4,lw=0,ls='none',label=txt)
    for i,title in enumerate(['90³, charge fit','96³, rank fit']):
        label(f,.5+2*i,1.111,title,size=7.45)
    f.legend(loc='upper center',ncol=2,fontsize=7.25,borderaxespad=.58,handlelength=1)
    return fig

def profiling(base):
    fig = canvas(107)
    method_key(fig)
    a, b, c, d = axes = [
        panel(fig, letter, title, 19+(i%2)*88, 16+49*(i//2), 67, 32, 16)
        for i, (letter, title) in enumerate(zip("abcd", [
            "FFT kernel time per capture", "FFT share of all kernels",
            "Induced fields within FFTs", "Near-field, correction and fused kernels"]))]
    fft, gpu = base.load("fft.csv"), base.load("profiling_categories.csv")
    cases = ["A-21k", "A-171k", "L1", "H-21k", "H-171k"]
    labels = ["A-21k", "A-171k", "1EZG", "H-21k", "H-171k"]

    def duration(rows):
        return sum(int(r["kernel_time_ns"]) for r in rows)

    for i, case in enumerate(cases):
        values = []
        for name, _, _ in METHODS:
            f = base.select(fft, case=case, method=name)
            g = base.select(gpu, case=case, method=name)
            tf, tg = duration(f), duration(g)
            assert tf == duration(base.select(g, category="fft_direction_unknown"))
            ti = duration([r for r in f if r["phase"]=="induced_dipoles"
                           or r["phase"].startswith("electrostatics_induced_")])
            tn = duration(base.select(g, category="near_or_correction"))
            values.append((tf/1e9, 100*tf/tg, 100*ti/tf, 100*tn/tg))
        for ax, pair in zip(axes, zip(*values)):
            if case=="A-171k":
                ax.axvspan(i-.47, i+.47, color="#EFF3F8", ec="none", zorder=0)
            for j, (method, clr, mk) in enumerate(METHODS):
                x = i+(j-.5)*.34
                ax.plot(x, pair[j], marker=mk, ms=4.35, mew=.95, color=clr,
                        mfc="white" if method=="PME" else clr, zorder=3)
                if case=="A-171k" and ax in (a, b):
                    label = f"{pair[j]:.2f}" if ax is a else f"{pair[j]:.1f}%"
                    ax.annotate(label, (x, pair[j]), xytext=(0, -10 if not j else 9),
                                ha="center", va="center", color=clr,
                                fontsize=7, textcoords="offset points")
    a.set(yscale="log", ylim=(.042, 83), yticks=[.1, 1, 10, 50],
          yticklabels=["0.1", "1", "10", "50"], ylabel="Summed FFT time (s)")
    a.yaxis.set_minor_locator(NullLocator())
    b.set(ylim=(-3, 60), yticks=[0, 15, 30, 45, 60], ylabel="Share of kernel time (%)")
    c.set(ylim=(46, 101), yticks=[50, 60, 70, 80, 90, 100], ylabel="Share of FFT time (%)")
    d.set(ylim=(-4, 101), yticks=[0, 25, 50, 75, 100], ylabel="Share of kernel time (%)")
    for ax in axes:
        ax.set(xlim=(-.5, len(labels)-.5), xticks=range(len(labels)), xticklabels=labels)
        ax.axvline(2.5, color=GRID, lw=.6)
    return fig


def spectral_peaks(omega, amplitude):
    """Sampled maxima over complete half-open pi-wide bins, at bin centres."""
    edges = np.arange(int(omega[-1]/np.pi)+1)*np.pi
    ix = np.searchsorted(omega, edges)
    assert ix[0]==0 and np.all(np.diff(ix)>0)
    peaks = np.maximum.reduceat(amplitude[:ix[-1]], ix[:-1])
    return (edges[1:]+edges[:-1])/2, peaks


def windows(base):
    fig = canvas(121)
    a, b, c, d = [
        panel(fig, letter, title, 20+(i%2)*88, 16+56*(i//2), 66, 36, 17)
        for i, (letter, title) in enumerate(zip("abcd", [
            "Window decay near the boundary", "Fourier spectra of the ideal windows",
            "Effect of the fitted coefficients", "Aliasing versus oversampling"]))]
    curves = [("plain_same_cw", PME, "o", "-", "Plain control"),
              ("archived_q2", ESP, "s", (0, (4, 1.6)), "Modified (q = 2)"),
              ("plain_candidate", ALT, "^", (0, (1.1, 1.3)), "Plain candidate")]
    key(fig, [Line2D([], [], color=clr, marker=mk, ls=ls, lw=1.05, ms=4, label=label)
              for _, clr, mk, ls, label in curves])
    w = base.load("window_comparison/windows.csv")
    spectrum = base.load("window_comparison/spectrum.csv")
    alias = base.load("window_comparison/alias_proxy.csv")
    z, omega = base.array(w, "z"), base.array(spectrum, "omega_rad")
    keep = (z>=0) & (z<1)
    for field, clr, mk, ls, label in curves:
        x, peak = spectral_peaks(omega, base.array(spectrum, field))
        a.plot(1-z[keep], base.array(w, field)[keep], color=clr, ls=ls, lw=1.05)
        b.plot(x, peak, color=clr, ls=ls, lw=1.05)
        data = base.select(alias, window=field)
        eta = base.array(data, "eta")
        proxy = base.array(data, "split_weighted_rms")*1e6
        chosen = np.flatnonzero(np.isin(eta, [1, 1.25, 1.5, 2, 3, 4]))
        d.plot(eta, proxy, color=clr, marker=mk, markevery=chosen.tolist(), ms=4, mew=.85,
               lw=1.05, ls=ls, mfc="white" if field!="archived_q2" else clr)
        if field=="archived_q2":
            for k, offset, digits in [(1, (6, 0), 2), (2, (0, 11), 3)]:
                value, = proxy[eta==k]
                d.annotate(f"{value:.{digits}f}", (k, value), xytext=offset,
                           ha="left" if k==1 else "center", va="center",
                           textcoords="offset points", color=ESP, fontsize=8.0)
    for field, label, clr, style in [
            ("archived_q2", "Ideal", ESP, (0, (4, 1.6))),
            ("archived_q2_fitted", "Stored fit", INK, "-")]:
        x, peak = spectral_peaks(omega, base.array(spectrum, field))
        c.plot(x, peak, color=clr, lw=1.10, ls=style, label=label)
    c.legend(loc="upper right", bbox_to_anchor=(.975, .94))
    a.set(xscale="log", yscale="log", xlim=(.0018, 1.06), ylim=(7e-11, 2),
          xticks=[.002, .01, .1, 1], xticklabels=["0.002", "0.01", "0.1", "1"],
          yticks=[1e-10, 1e-8, 1e-6, 1e-4, 1e-2, 1],
          xlabel=r"Distance from boundary, $1-z$", ylabel=r"$W(z)/W(0)$")
    for ax in (b, c):
        ax.set(xscale="log", yscale="log", xlim=(1.35, 2450), ylim=(7e-15, 3),
               xticks=[2, 10, 100, 1000], xticklabels=["2", "10", "100", "1,000"],
               yticks=[1e-14, 1e-10, 1e-6, 1e-2, 1], xlabel=r"Angular frequency, $\omega$ (rad)",
               ylabel=r"Peak $|B(\omega)/B(0)|$")
        guides(ax, "x", np.pi*9/2)
        ax.text(np.pi*9/2*1.12, 2.2e-13, "Nyquist", ha="left", va="center",
                color=MUTED, fontsize=7)
    d.set(xscale="log", yscale="log", xlim=(.948, 4.21), ylim=(.12, 10),
          xticks=[1, 1.25, 1.5, 2, 3, 4], xticklabels=["1", "1.25", "1.5", "2", "3", "4"],
          yticks=[.2, .5, 1, 2, 5, 10], yticklabels=["0.2", "0.5", "1", "2", "5", "10"],
          xlabel=r"Oversampling, $\eta$", ylabel=r"Alias proxy, $10^6 A(\eta)$")
    for ax in (a, b, c, d):
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())
    for ax in (a, b, c):
        ax.tick_params(axis="y", labelsize=8)  # Keep log exponents legible in the manuscript.
    return fig


def short_drift(base):
    fig = canvas(108)
    traces = base.load("hippo_p5/short_nve_energy.csv")
    stats = base.load("hippo_p5/short_nve_statistics.csv")
    variants = [("analytic7", ESP, "ESP, analytic (degree 7)"),
                ("table7", ESP, "ESP, table (degree 7)"),
                ("table4", ESP, "ESP, table (degree 4)"),
                ("PME_0p7", PME, "PME")]
    for i, (variant, clr, title) in enumerate(variants):
        rows = base.select(traces, variant=variant)
        t = base.array(rows, "time_ps")
        y = 1000*base.array(rows, "delta_energy_kJ_mol_atom")
        slope, intercept = np.polyfit(t, y, 1)
        recorded = float(base.one(stats, variant=variant)["drift_kJ_mol_ns_atom"])
        # 1000 J/kJ cancels the 1000 ps/ns in the stored signed slope.
        assert len(t)==1001 and np.isclose(slope, recorded, atol=1e-11, rtol=1e-7)
        ax = panel(fig, "abcd"[i], title, 19+88*(i%2), 10+53*(i//2), 67, 32, 16)
        ax.text(1, 1+4.4/32, f"Drift {1000*recorded:+.4f}".replace("-", "−")
                + r" J mol$^{-1}$ ns$^{-1}$ atom$^{-1}$",
                transform=ax.transAxes, ha="right", va="baseline", color=MUTED, fontsize=8)
        ax.plot(t, y, lw=.48, color=clr, alpha=.46)
        ax.plot(t, intercept+slope*t, lw=1.25, color=INK)
        ax.set(ylim=(-.16, .16), yticks=[-.1, 0, .1],
               yticklabels=["−0.1", "0", "0.1"],
               xlim=(0, 100), xticks=[0, 25, 50, 75, 100],
               xlabel="NVE time (ps)", ylabel=r"$\Delta E/N$ (J mol$^{-1}$ atom$^{-1}$)")
    return fig



def sensitivity(_):
    from target_sensitivity import verify,change,series
    verify()
    fig=canvas(183)
    a,b=[panel(fig,k,title,22+87*i,16,65,42,19)
         for i,(k,title) in enumerate(zip('ab',['Multipole force, five points to four','Induced dipoles, five points to four']))]
    c,d=[panel(fig,k,title,22+87*i,78,65,35,19)
         for i,(k,title) in enumerate(zip('cd',['Reselection among 12 timed settings','Fixed selections on 20 new frames']))]
    pairs=list(change())
    styles=[('rank',PME,'o','white'),('charge',ESP,'s',ESP)]
    key(fig,[Line2D([],[],color=col,ls='none',marker=mk,ms=4.5,mfc=fill,
        label=fit.capitalize()+' fit') for fit,col,mk,fill in styles]+[
        Line2D([],[],color=ALT,marker='x',ms=5,ls='none',label='Rank fit crosses target')])
    grid=[f"{p['rc_nm']:.2f}, {p['N']}³" for p in pairs[::2]]
    for ax,field,xlim,xticks in [(a,'force_pct',(-13.0,32),[-10,0,10,20,30]),
                                (b,'dipole_pct',(-7,147),[0,30,60,90,120])]:
        ax.set(xlim=xlim,xticks=xticks,ylim=(7.6,-.62),yticks=range(8),yticklabels=grid,
               xlabel='Change in maximum error (%)',ylabel='Cutoff (nm), grid')
        for j in [1.5,3.5,5.5]:ax.axhline(j,color=GRID,lw=.55)
        guides(ax,'x',0)
        for i,p in enumerate(pairs):
            j=i%2
            fit,col,mk,fill=styles[j]
            assert p['fit']==fit
            y=i//2+(.14 if j else -.14)
            x=p[field]
            crossed=p['crosses'] and ax is b
            ax.hlines(y,0,x,color=col,lw=.78)
            if crossed:ax.plot(x,y,'x',color=ALT,mew=1.15,ms=5)
            else:ax.plot(x,y,color=col,marker=mk,ms=4.1,mew=.88,mfc=fill)
    z=series()
    X=np.array([p['target']*1.e4 for p in z])
    Y=np.array([p['ratio'] for p in z])
    for ax in (c,d):
        ax.set(xlim=(.879,1.002),xticks=[.88,.91,.94,.97,1],xticklabels=['0.88','0.91','0.94','0.97','1.00'],
               xlabel='Common target (×$10^{-4}$)')
    c.set(ylim=(1.025,1.252),yticks=[1.05,1.10,1.15,1.20,1.25],ylabel='PME time / ESP time')
    c.step(X,Y,where='post',lw=1.35,color=ESP)
    transitions=np.r_[0,1+np.where(abs(np.diff(Y))>1.e-8)[0],len(z)-1]
    c.plot(X[transitions[:-1]],Y[transitions[:-1]],ls='none',color=ESP,marker='o',ms=4)
    for i,j in zip(transitions[:-1],transitions[1:]):
        x=.5*(X[i]+X[j])
        label(c,x,Y[i],f'{Y[i]:.3f}×',ESP,dy=10,size=7.6)
        label(c,x,Y[i],f"{z[i]['PME_N']} / {z[i]['ESP_N']}",PME,dy=-10,size=7.25)
    d.set(ylim=(-1.6,25),yticks=[0,5,10,15,20],ylabel='Frames above target')
    for i,(method,col,mk) in enumerate(METHODS):
        y=np.array([p[method+'_original_failing_frames'] for p in z])
        d.step(X,y,where='post',color=col,lw=1.16,ls='-' if method=='ESP' else (0,(3,1.4)),label=method)
        if method=='ESP':
            for x,dy in [(.95,4),(.96,9.6)]:
                row=np.where(abs(X-x)<1.e-10)[0][0]
                d.plot(X[row],y[row],marker=mk,color=col,ms=4)
                label(d,X[row],y[row],str(y[row]),col,dx=7 if dy<8 else 5.8,dy=dy,size=7.6)
    legend(d,'upper right',2)
    e,f=[panel(fig,k,title,22+87*i,133,65,34,19)
         for i,(k,title) in enumerate(zip('ef',['ESP force errors on the five initial frames',
                                                  'Recomputed errors at three shifted origins']))]
    offset_diagnostics(e,f)
    return fig

def energy_by_start(me):
    from paired_energy import collect
    pairs = collect()[0]
    fig = canvas(73)
    key(fig,[Line2D([],[],color=ESP,marker='s',ls='none',ms=4.8,label='One 2 ns fit'),
             Line2D([],[],color=PME,marker='o',ls='none',ms=5,mfc='white',label='Separate intercepts for eight 250 ps segments')])
    for j,(model,title) in enumerate([('A-21k','AMOEBA, 60³ ESP'),('H-21k','Rigid HIPPO, 90³ and 42³ ESP')]):
        ax = panel(fig,'ab'[j],title,18+89*j,16.6,67,40,15)
        data = [r for r in pairs if r['case']==model]
        ax.set(ylim=(4.53,-1.19),yticks=range(5),yticklabels=[str(r['seed']) for r in data],
               ylabel='NVT seed',xlabel='|Drift| difference (J mol$^{-1}$ ns$^{-1}$ atom$^{-1}$)',
               xlim=(-1,1.08) if j==0 else (-.221,.115),
               xticks=[-1,-.5,0,.5,1] if j==0 else [-.20,-.10,0,.10])
        guides(ax,'x')
        for idx,row in enumerate(data):
            x=row['delta_abs_whole']
            y=row['delta_abs_separate_intercepts']
            ax.plot([x,y],[idx,idx],color='#ABB9C5',lw=1.05,zorder=2)
            ax.plot(x,idx,'s',ms=5.0,color=ESP,mew=.75,zorder=4)
            ax.plot(y,idx,'o',ms=5.1,mfc='white',color=PME,mew=1.05,zorder=3)
        ax.text(.03,.919,'Lower with ESP',color=ESP,fontsize=7.4,transform=ax.transAxes)
        ax.text(.988,.919,'Lower with PME',color=PME,fontsize=7.4,ha='right',transform=ax.transAxes)
    return fig

def static_gaps(_):
    from static_gaps import pairs, DISPLAY, inputs
    rows = inputs()
    pts = list(pairs())
    fig = canvas(150)
    key(fig, [Line2D([],[],color=ESP,marker='s',ls='none',ms=4,label='Smaller error with ESP'),
              Line2D([],[],color=PME,marker='o',mfc='white',ls='none',ms=4.2,label='Smaller error with PME'),
              Line2D([],[],color=MUTED,ls=(0,(3,2.5)),lw=.78,label='Equal errors')], y=3.5)
    for i, case in enumerate(DISPLAY):
        row = rows[case]
        layers = row['streams']
        n, m = [layers[k]['grid'] for k in ('PME','ESP')]
        name = ('Water' if i < 2 else '1EZG') + f", {row['cutoff_nm']:.2f} nm"
        title = f'{name}     {n}³ PME and {m}³ ESP'
        ax = panel(fig,'abcd'[i],title,24+88*(i%2),16+69*(i//2),51,51,17)
        unit = (.03, .03, .08, .02)[i]
        ticks = np.arange(5)*unit
        top = 4.02*unit
        labs = ['0'] + [f'{v:.2f}' for v in ticks[1:]]
        ax.set(xlim=(-.025*unit,top), ylim=(-.025*unit,top), xticks=ticks, yticks=ticks,
               xticklabels=labs, yticklabels=labs,
               xlabel='PME error (kJ mol$^{-1}$)', ylabel='ESP error (kJ mol$^{-1}$)')
        ax.plot([0,4*unit],[0,4*unit],color=MUTED,lw=.78,ls=(0,(3,2.5)),zorder=1)
        block = [r for r in pts if r['case']==case]
        for r in block:
            s = r['ESP_smaller']
            ax.plot(r['PME_kJ_mol'],r['ESP_kJ_mol'],'s' if s else 'o',
                    color=ESP if s else PME,mfc=ESP if s else 'white',ms=3.55 if s else 4.1,mew=.77)
        k = sum(r['ESP_smaller'] for r in block)
        label(ax,.15*unit,3.70*unit,f'ESP lower\n{k} of 10',INK,ha='left',size=7.55)
    return fig

def signed_windows(me):
    from signed_drift import compare
    rows=list(compare())
    fig=canvas(76)
    key(fig,[Line2D([],[],color='#7C909F',lw=3.5,label='Range across 2 ns windows within one 50 ns trajectory'),
             Line2D([],[],marker='o',ls='none',ms=4.6,color=INK,label='Five independently prepared 2 ns runs')])
    for j,(case,title) in enumerate([('A-21k','AMOEBA'),('H-21k','Rigid HIPPO')]):
        ax=panel(fig,'ab'[j],title,17+89*j,19,68,40,14)
        ax.set(ylim=(1.55,-.63),yticks=[0,1],yticklabels=['PME','ESP'],
               xlabel='Signed drift (J mol$^{-1}$ ns$^{-1}$ atom$^{-1}$)',
               xlim=(-.84,2.15) if j==0 else (-.22,.46),
               xticks=[-.5,0,.5,1,1.5,2] if j==0 else [-.2,-.1,0,.1,.2,.3,.4])
        guides(ax,'x')
        ax.axhline(.515,lw=.55,color=GRID,zorder=1)
        for idx,(method,col) in enumerate([('PME',PME),('ESP',ESP)]):
            r,=[a for a in rows if a['case']==case and a['method']==method]
            lo,hi=r['lo_window'],r['hi_window']
            y=idx-.16
            ax.plot([lo,hi],[y,y],lw=3.5,color='#7C909F',solid_capstyle='butt')
            for pos in (lo,hi):
                offset = (-3.65 if pos==lo else 9.20) if j and idx else 0
                label(ax,pos,y-.195,f'{pos:+.3f}'.replace('-','−'),INK,size=7.4,dx=offset)
            xs=[r[f'pair_{k}'] for k in range(5)]
            ax.plot(xs,idx+np.linspace(.013,.413,5),marker='o',ms=4.65,ls='none',color=col,mec='white',mew=.48)
    return fig

BUILD={'Figure1_ESP_POL':split,'accuracy':accuracy,'cutoffs':cutoffs,'transfer':transfer,'md_speed':speed,'quality':quality,'application':application,
       'coefficient_checks':coefficient_checks,'decisions':decisions,'trial_selection':trial_selection,'cutoff_survey':cutoff_survey,'sensitivity':sensitivity,'profiling_details':profiling,'window_comparison':windows,'hippo_p5_diagnostics':short_drift,'water_validation':validation,'energy_by_start':energy_by_start,'signed_windows':signed_windows,'static_gaps':static_gaps}
GROUPS={k:['ab','cd'] for k in BUILD}
GROUPS.update(signed_windows=['ab'],energy_by_start=['ab'],sensitivity=['ab','cd','ef'],accuracy=['ab','cd','ef'],cutoffs=['ab','cd','ef'],transfer=['ab','cd','ef'],trial_selection=['ab','cd','ef'],cutoff_survey=['ab','cd','ef'],md_speed=['ab','cd','ef','gh'],quality=['ab','cd','ef'],Figure1_ESP_POL=['abc','def'],application=['abc','def'],coefficient_checks=['ab','cd','ef','gh'],decisions=['ab','cd','ef','gh'])
def main():
    import sys
    parser=argparse.ArgumentParser()
    parser.add_argument('names',nargs='*')
    parser.add_argument('--png',type=Path,help='Optional 600 dpi print previews')
    parser.add_argument('--svg',type=Path)
    parser.add_argument('--qa',type=Path,help='Optional directory for panel alignment checks')
    args=parser.parse_args()
    for k in (args.names or BUILD):
        f=BUILD[k]() if list(BUILD).index(k)<7 else BUILD[k](sys.modules[__name__])
        f.canvas.draw()
        if args.qa:
            from audit_panel_alignment import require_matplotlib_panel_alignment
            rows=[list(x) for x in GROUPS[k]]
            cols=[list(x) for x in zip(*rows)] if len(rows)>1 and len(set(map(len,rows)))==1 else []
            require_matplotlib_panel_alignment(f,json_out=args.qa/(k+'.json'),tolerance_pt=1.5,
                 gutter_tolerance_pt=1.5,strict=True,require_panel_labels=True,row_groups=rows,column_groups=cols)
        root=DIR.parents[2]/'figures'/('main' if list(BUILD).index(k)<7 else 'supplementary')
        root.mkdir(exist_ok=True,parents=True)
        f.savefig(root/(k+'.pdf'),metadata={'CreationDate':None})
        if args.png:
            args.png.mkdir(exist_ok=True,parents=True)
            f.savefig(args.png/(k+'.png'),dpi=600)
        if args.svg:
            args.svg.mkdir(exist_ok=True,parents=True)
            f.savefig(args.svg/(k+'.svg'),metadata={'Date':None})
        plt.close(f)
if __name__=='__main__': main()
