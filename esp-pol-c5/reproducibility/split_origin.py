"""Vary the relative origin across the two A-21k grids and six scalar splits.
Double precision at fixed coordinates. Reuses the same two assignment windows.
"""
from origin_response import sp,Water,Operator,make_hybrid,rr,base,prepare,inputs,shifted,DATA,norm,dotcos
from cross_width import choices, order, betas, swap_window, single
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import copy,csv,os,sys,argparse,subprocess,tempfile
import numpy as np

def process(item):
    idx,x,B,stage=item
    L=B[0,0]
    np.testing.assert_allclose(B,np.eye(3)*L)
    s=Water(base.records,x,L,.9)
    y,_,_=Operator(s,base.designs['rank5']).solve()
    ref=Operator(s,5.75/.9,144,16)
    u,r,_=ref.solve(y,tol=1.e-11)
    F=ref.force(u)
    field=ref.rhs.copy()
    del ref,y,s
    out=[]
    for rc,n in choices:
        w=Water(base.records,x,L,rc/100)
        ps=[b*100/rc for b in betas]+[base.designs[k+'5'] for k in ('rank','charge')]+[single()]
        for m,(name,p) in enumerate(zip(order,ps)):
            op=Operator(w,p,n)
            if np.isscalar(p):op=swap_window(op,p,'fitted')
            for delta in [0.,.5]:
                h=shifted(op,[delta]*3)
                aux=copy.copy(h)
                aux.rhs=field
                uT,a,_=aux.solve(u,tol=1.e-11)
                t=(uT-u)/norm(u)
                v,e,_=h.solve(u,tol=1.e-11)
                b=(v-uT)/norm(u)
                assert abs(norm(b+t)-rr(v,u))<1.e-14
                out.append(dict(stage=stage,frame=idx,rc_nm=rc/100,N=n,scalar=name,
                    beta=betas[m] if m<3 else None,delta4=delta,
                    geometry='staggered' if delta==0 else 'aligned',
                    force=rr(h.force(v),F),dipole=rr(v,u),permanent=norm(b),coupling=norm(t),
                    cosine=dotcos(b,t),residual=e,aux_residual=a,ref_residual=r))
                del h,aux
            del op
        del w
    return out

def check(rows):
    from cross_width import archived as cross
    from origin_response import archived as matched
    c={(int(v['snapshot']), int(v['N']), v['scalar']):v for v in cross() if int(v['uu'])==4}
    d={(v['stage'],int(v['frame']),float(v['delta4'])):v for v in matched() if float(v['delta5'])==0}
    assert len(rows)==35*24
    for i,v in enumerate(rows):
        j,k=divmod(i,24)
        stage='screen' if j<15 else 'later'
        frame=j if j<15 else j-15
        n=choices[k//12][1]
        name=order[(k//2)%6]
        assert (v['stage'],int(v['frame']),int(v['N']),v['scalar'],float(v['delta4']))==(stage,frame,n,name,(k%2)*.5)
        assert max(float(v[q]) for q in ['residual','aux_residual','ref_residual'])<1.02e-11
        b,t,g,y=[float(v[q]) for q in ['permanent','coupling','cosine','dipole']]
        assert abs(b*b+t*t+2*b*t*g-y*y)<1.e-18
        def compare(u,keys):
            for q in keys:np.testing.assert_allclose(float(v[q]),float(u[q]),atol=3.e-10,rtol=1.e-5)
        if j<15 and k%2==0:compare(c[j,n,name],['force','dipole'])
        if n==90 and name=='charge':compare(d[stage,frame,(k%2)*.5],['force','dipole','cosine','permanent','coupling'])
    paired={(v['stage'],int(v['frame']),int(v['N']),v['geometry'],v['scalar']):v for v in rows}
    single_rows=[k[:-1] for k in paired if k[-1]=='single']
    assert len(single_rows)==140
    for k in single_rows:
        assert all(float(paired[k+('single',)][q])<float(paired[k+(fit,)][q])
                   for q in ('force','dipole') for fit in ('rank','charge'))
    return rows
def archived():
    with (DATA/'split_origin.csv').open() as f:return check(list(csv.DictReader(f)))

def summary(rows):
    for rc,n in choices:
        for name in order:
            for g in ['staggered','aligned']:
                z=[a for a in rows if int(a['N'])==n and a['scalar']==name and a['geometry']==g]
                assert len(z)==35
                x=dict(rc_nm=rc/100,N=n,scalar=name,geometry=g)
                for q in ['cosine','dipole','force']:
                    y=np.asarray([float(a[q]) for a in z])
                    x[q+'_min']=y.min()
                    x[q+'_max']=y.max()
                    if q!='cosine':x[q+'_fail']=int(sum(y>1.e-4))
                yield x
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
               str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        with ProcessPoolExecutor(max_workers=args.workers,initializer=prepare,initargs=[lib]) as p:
            rows=[]
            for batch in p.map(process,inputs()):
                rows.extend(batch)
                if len(rows)%120==0:print('Frames',len(rows)//24,file=sys.stderr,flush=True)
    check(rows)
    if args.check:
        for a,b in zip(rows,archived()):
            for k in ['force','dipole','permanent','coupling','cosine']:np.testing.assert_allclose(a[k],float(b[k]),atol=3.e-10,rtol=1.e-5)
        print('Verified 35 frames, 2 grids, 6 splits and 2 relative origins')
    else:
        w=csv.DictWriter(sys.stdout,list(rows[0]))
        w.writeheader()
        w.writerows(rows)
if __name__=='__main__':main()
