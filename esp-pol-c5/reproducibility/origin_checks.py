"""Paired changes of mesh origin and the original single-mode control, A-21k.
Reanalysis of fixed configurations in double precision. No clock or GPU queries.
"""
import os,csv,argparse,copy,subprocess,tempfile
from pathlib import Path
import numpy as np
import static_particles as sp
from static_particles import Water,Operator,norm,rr,dotcos,experiment,A
from endpoint_test import radial,even_basis
from seven_cutoffs import DATA,DIR,validate
# Offsets in units of L/180. The first shift is one fine grid spacing.
SHIFTS=[(0,0,0),(2,0,0),(0,1,0),(3,3,3)]
def inputs():
    with np.load(A/'frames.npz',allow_pickle=False) as f:
        for x,B,i in zip(f['positions_nm'],f['box_vectors_nm'],f['indices']):
            yield x,B,dict(frame=int(i),seed=None,time_ps=None)
    with np.load(DATA/'holdout.npz',allow_pickle=False) as f:
        for x,B,seed,t in zip(f['positions_nm'],f['box_vectors_nm'],f['seeds'],f['times_ps']):
            yield x,B,dict(frame=None,seed=int(seed),time_ps=int(round(t)))
def shifted(op,v):
    # Keep pair geometry and the external reference fixed. Translate mesh phases only.
    t=copy.copy(op)
    x=t.s.x+t.s.L*np.asarray(v)/180
    t.ids,t.w,_=sp.mesh_weights(x,t.s.L,t.N,t.P,t.P!=5)
    t.rhs=op.rhs-op.mesh(t.s.d,True)+t.mesh(t.s.d,True)
    return t
def single():
    p=even_basis(14.471,1,48)[0]
    return p/p[0]
def process(index):
    x,B,meta=coords[index]
    L=B[0,0]
    s=Water(records,x,L,.9)
    warm=Operator(s,design)
    u,_,_=warm.solve()
    del warm
    ref=Operator(s,5.75/.9,144,16)
    y,_,_=ref.solve(u,tol=1e-11)
    f=ref.force(y)
    test_ref=None
    if meta['seed']==730219 and meta['time_ps']==60:
        a=shifted(ref,SHIFTS[1])
        y1,_,_=a.solve(y,tol=1e-11)
        test_ref=(a.force(y1),y1)
        del a
    del ref
    out=[]
    for n,r,p,mode in ([(60,.9,single(),'single')] if index<5 else [])+[(90,.6,design,'rank5'),(30,1.2,design,'rank5')]:
        water=Water(records,x,L,r) if n!=60 else s
        base=Operator(water,p,n)
        for v in (SHIFTS if n!=60 else SHIFTS[:1]):
            t=shifted(base,v) if any(v) else base
            z,res,_=t.solve(y)
            fixed=t.force(y)
            solved=t.force(z)
            a,b=fixed-f,solved-fixed
            extra=test_ref is not None and v==SHIFTS[1]
            out.append(dict(**meta,scalar=mode,rc_nm=r,N=n,dx=v[0],dy=v[1],dz=v[2],
                       fifth_limit=radial(p,5,1.),fixed=rr(fixed,f),response=norm(b)/norm(f),
                       force=rr(solved,f),dipole=rr(z,y),cosine=dotcos(a,b),
                       percent=100*(norm(solved-f)/norm(a)-1),residual=res,
                       shifted_ref_force=rr(test_ref[0],f) if extra else None,
                       shifted_ref_dipole=rr(test_ref[1],y) if extra else None,
                       against_shifted_force=rr(solved,test_ref[0]) if extra else None))
            del t
        del base,water
    return out
def setup(lib):
    global records,coords,design
    sp.initialize(lib)
    coords=list(inputs())
    assert len(coords)==15
    records=sp.parse()
    design=experiment('controls')['rank5']
def archived():
    with (DIR/'origin_checks.csv').open() as f:
        return [{k:(v if k=='scalar' else float(v) if v else None) for k,v in r.items()} for r in csv.DictReader(f)]
def run():
    import multiprocessing as mp
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,default=1,choices=[1,2])
    args=parser.parse_args()
    validate()
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        data=[]
        with mp.get_context('spawn').Pool(args.workers,initializer=setup,initargs=(lib,)) as pool:
            for part in pool.imap(process,range(15)):
                data.extend(part)
                print(len(data),part[0]['frame'],part[0]['seed'],part[0]['time_ps'],flush=True)
        assert len(data)==125
        if args.out:
            with args.out.open('w',newline='') as out:
                writer=csv.DictWriter(out,list(data[0]))
                writer.writeheader()
                writer.writerows(data)
        if args.check:
            ref=archived()
            assert len(ref)==125
            for row,saved in zip(data,ref):
                for k in ['frame','seed','time_ps','rc_nm','N','scalar','dx','dy','dz']:
                    assert row[k]==saved[k]
                for k in ['force','dipole','response','fixed','cosine','percent','fifth_limit','against_shifted_force']:
                    if row[k] is not None:np.testing.assert_allclose(row[k],saved[k],rtol=5.e-5,atol=1.e-10)
            print('Verified 125 control records.')
if __name__=='__main__':run()
