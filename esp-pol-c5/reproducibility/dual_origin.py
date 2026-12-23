"""Static algebraic test of unequal right-hand sides on archived A-21k frames.

Reuse the additive vector defined for dual_response.py on the first frame.
Its entries stay fixed in atom index and laboratory axes throughout. This
is not a new force field, a performance experiment or a physical trajectory.
"""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import sys,tempfile,os,copy,subprocess,csv,argparse
from pathlib import Path
from origin_response import Water,Operator,base,prepare,inputs,shifted,DATA,norm,rr,dotcos

path=DATA/'dual_origin.csv'
def solve(op,rhs,initial=None):
    alt=copy.copy(op)
    alt.rhs=rhs
    y,e,_=alt.solve(initial,tol=1.e-11)
    return y,e

def both(op,u,v):
    # Polarization identity. F(m) = F0 + Lm + Q(m,m).
    # The cross contraction at u+v,u-v has Q(u,u)-Q(v,v).
    return op.force(u)+op.force(np.zeros_like(u))-.5*(op.force(v)+op.force(-v))

def process(item):
    (j,x,B,stage),a=item
    L=B[0,0]
    main=Operator(Water(base.records,x,L,.60),base.designs['charge5'],90)
    warm,_,_=main.solve()
    ref=Operator(Water(base.records,x,L,.90),5.75/.90,144,16)
    b=ref.rhs.copy()
    u,er=solve(ref,b,warm)
    v,es=solve(ref,a)
    F=both(ref,u,v)
    F0=ref.force(u)
    del ref
    rows=[]
    for pos,g in [(0.,'staggered'),(.5,'aligned')]:
        h=shifted(main,[pos]*3)
        uh,eu=solve(h,h.rhs,u)
        vh,ev=solve(h,a,v)
        w,ew=solve(h,b,u)
        f=both(h,uh,vh)
        # The permanent-field contribution is identical for the two sources.
        p=uh-w
        z=w-u
        extra=vh-v
        out=dict(stage=stage,frame=j,geometry=g,seed=59261,
                 source_over_field=norm(a)/norm(h.rhs),channel_distance=norm(2*vh)/norm(uh+vh),
                 residual=max(er,es,eu,ev,ew),force_equal=rr(h.force(uh),F0),
                 force=rr(f,F),dipole_equal=rr(uh,u),
                 cross_equal=2*np.sum(p*z)/norm(u)**2,extra=norm(extra)/norm(u))
        for sign,key in [(1,'direct'),(-1,'polar')]:
            m=u+sign*v
            t=z+sign*extra
            scale=norm(m)
            out[key]=rr(uh+sign*vh,m)
            out[key+'_permanent']=norm(p)/scale
            out[key+'_coupling']=norm(t)/scale
            out[key+'_cosine']=dotcos(p,t)
            out[key+'_cross']=2*np.sum(p*t)/scale**2
            out[key+'_scale']=scale/norm(u)
        if not pos and j==0 and stage=='screen':
            # Compare with the independent opposite-channel force projection.
            from dual_response import archived as prior
            old=prior()[0]
            assert abs(out['channel_distance']-float(old['channel_distance_over_direct']))<1.e-8
            dirs=f/np.max(abs(f))
            phase=x*(90/L)*16
            dirs[abs(phase-np.rint(phase))<1.1*5.e-6*(90/L)*16]=0
            np.testing.assert_allclose(-np.sum(dirs*f),float(old['opposite_channel']),rtol=5.e-9)
        rows.append(out)
    return rows

def check(rows):
    import split_origin as orig
    prev={(v['stage'],int(v['frame']),v['geometry']):v for v in orig.archived()
          if v['scalar']=='charge' and int(v['N'])==90}
    assert len(rows)==len(prev)==70
    assert {(v['stage'],int(v['frame']),v['geometry']) for v in rows}==set(prev)
    for v in rows:
        p=prev[v['stage'],int(v['frame']),v['geometry']]
        assert float(v['residual'])<1.02e-11
        for k in ['force','dipole']:
            np.testing.assert_allclose(float(v[k+'_equal']),float(p[k]),atol=5.e-11,rtol=1.e-6)
        sq=cross=0.
        for k in ('direct','polar'):
            e,t,z,r,c,s=[float(v[k+q]) for q in ['','_permanent','_coupling','_cosine','_cross','_scale']]
            np.testing.assert_allclose(e**2,t*t+z*z+c,atol=1.e-17,rtol=1.e-9)
            np.testing.assert_allclose(2*t*z*r,c,atol=1.e-19)
            sq+=e**2*s*s/2
            cross+=c*s*s/2
        np.testing.assert_allclose(sq,float(v['dipole_equal'])**2+float(v['extra'])**2,atol=1.e-17)
        np.testing.assert_allclose(cross,float(v['cross_equal']),atol=1.e-17)
    return rows
def archived():
    with path.open() as f:return check(list(csv.DictReader(f)))
def summary(rows):
    lookup={(v['stage'],int(v['frame']),v['geometry']):v for v in rows}
    for k in ('force','direct','polar','direct_cross','polar_cross','extra'):
        a=np.array([[float(lookup[t,j,geom][k]) for geom in ['aligned','staggered']]
                    for t,j,g in lookup if g=='aligned'])
        yield dict(metric=k,frames=len(a),aligned_min=a[:,0].min(),aligned_max=a[:,0].max(),
                   staggered_min=a[:,1].min(),staggered_max=a[:,1].max(),
                   lower=int(sum(a[:,1]<a[:,0])),change_sign=int(sum(a[:,1]*a[:,0]<0)))
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    p.add_argument('--workers',type=int,default=1)
    args=p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                       str(Path(__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        prepare(lib)
        frames=list(inputs())
        _,x,B,_=frames[0]
        a=np.random.default_rng(59261).normal(size=x.shape)
        center=Operator(Water(base.records,x,B[0,0],.60),base.designs['charge5'],90)
        a*=norm(center.rhs)/norm(a)
        del center
        rows=[]
        with ProcessPoolExecutor(max_workers=args.workers,initializer=prepare,initargs=[lib]) as pool:
            for ix,group in enumerate(pool.map(process,((u,a) for u in frames))):
                rows.extend(group)
                if ix%5==0:print('Frame',ix+1,file=sys.stderr,flush=True)
        check(rows)
        if args.check:
            for x,y in zip(rows,archived()):
                for k,q in x.items():
                    if k in ['stage','frame','geometry','seed']:assert str(q)==y[k]
                    elif k!='residual':np.testing.assert_allclose(q,float(y[k]),rtol=2.e-5,atol=5.e-11)
        else:
            w=csv.DictWriter(sys.stdout,list(rows[0]));w.writeheader();w.writerows(rows)
        for v in summary(rows):print(v,file=sys.stderr)
if __name__=='__main__':main()
