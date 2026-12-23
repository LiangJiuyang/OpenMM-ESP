"""Recompute two selected hybrid stencils on saved coordinates, evaluating the full force.
No retraining, simulation or timing. Requires assignment_check.py on the import path.
"""
from assignment_check import *
from seven_cutoffs import DATA,validate

def frames():
    with np.load(A/'frames.npz',allow_pickle=False) as f:
        for x,B,i in zip(f['positions_nm'],f['box_vectors_nm'],f['indices']):
            yield x,B,dict(frame=int(i),seed=None,ps=None)
    with np.load(DATA/'holdout.npz',allow_pickle=False) as f:
        for i,(x,B,seed,t) in enumerate(zip(f['positions_nm'],f['box_vectors_nm'],f['seeds'],f['times_ps'])):
            yield x,B,dict(frame=None,seed=int(seed),ps=int(round(t)))

def verify():
    validate()
    check_basis('weighted')
    designs=experiment('controls')
    records=sp.parse()
    for i,(x,B,meta) in enumerate(frames()):
        s=Water(records,x,B[0,0],.9)
        warm=Operator(s,designs['rank5'])
        u,_,_=warm.solve()
        del warm
        ref=Operator(s,5.75/.9,144,16)
        y,res,_=ref.solve(u,tol=1e-11)
        force=ref.force(y)
        del ref,s
        water=Water(records,x,B[0,0],.6)
        for design,N in [('rank5',96),('charge5',90)]:
            op=Operator(water,designs[design],N)
            alt=stencil(op,'weighted')
            hybrid=make_hybrid(op,alt)
            for code,test in [('P5',op),('P4_mutual',hybrid)]:
                mu,res,it=test.solve(y)
                f=test.force(mu)
                work=None
                if i==0 and code=='P4_mutual':
                    work=gradient(op,alt,mu,'weighted')
                    assert work<2e-6
                yield dict(**meta,rc_nm=.6,N=N,fit=design,assignment=code,
                           multipole_force=rr(f,force),dipole=rr(mu,y),residual=res,extra_work_check=work)
            del test,hybrid,alt,op
        del water

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        sp.initialize(lib)
        writer=None
        for row in verify():
            if writer is None:
                writer=csv.DictWriter(sys.stdout,list(row))
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()
