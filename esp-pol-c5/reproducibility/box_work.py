"""Whole-box electrostatic work test for the AMOEBA endpoint controls.
Use identical reference dipoles and orientations along each static displacement.
No simulation, performance measurements, or changes to the reference code.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import os,csv,tempfile,subprocess,argparse,sys
import static_particles as sp
from endpoint_test import experiment,radial
from origin_checks import single
from cutoff_jump import terms

RC=.90
HS=(.000005,.000010,.000020)
PATH=Path(__file__).parent/'source_data'/'c5'/'box_work.csv'

def prep(lib):
    global records,profiles
    sp.initialize(lib)
    records=sp.parse()
    c=experiment('controls')
    profiles={'single':single(),'rank4':c['rank4'],'rank5':c['rank5']}

def sphere(s,mu,d,h):
    # Find every endpoint crossing. A water translates as one object.
    # r(t)=r+t*v, |v|<=2. Neither orientations nor the minimum image
    # can change on the crossing interval near rc < L/2.
    k=np.sqrt(np.einsum('ij,ij->i',d,d))
    assert np.max(k)<=1 and np.array_equal(d[::3],d[1::3]) and np.array_equal(d[::3],d[2::3])
    ij=sp.cKDTree(s.x%s.L,boxsize=s.L).query_pairs(RC+2*h,output_type='ndarray')
    i,j=ij.T
    u=s.x[i]-s.x[j]
    u-=s.L*np.rint(u/s.L)
    select=np.sum(u*u,axis=1)>=(RC-2*h)**2
    i,j,u=i[select],j[select],u[select]
    v=d[i]-d[j]
    a,b,c=(np.sum(v*v,axis=1),np.sum(u*v,axis=1),np.sum(u*u,axis=1)-RC**2)
    disc=b*b-a*c
    hit=(disc>0)&(a>0)
    roots=np.full((len(a),2),np.inf)
    roots[hit]=(-b[hit,None]+np.sqrt(disc[hit,None])*np.array([-1.,1.]))/a[hit,None]
    row,side=np.where(abs(roots)<h)
    x=roots[row,side]
    r=u[row]+x[:,None]*v[row]
    np.testing.assert_allclose(np.linalg.norm(r,axis=1),RC,atol=3.e-14,rtol=0.)
    i,j=i[row],j[row]
    assert np.all(i//3!=j//3)
    tau=.39*(RC/(s.damp[i]*s.damp[j]))**3
    assert np.min(tau)>300
    t,_=terms(s,mu,i,j,r)
    # The negative root enters the sphere, the positive root leaves.
    sign=1-2*side
    assert np.all(np.sign(np.sum(r*v[row],axis=1))==-sign)
    S=np.array([sign@w[:,0] for w in t])
    return len(i),int(sum(side==0)),S

def calculate(item):
    j,x,L=item
    s=sp.Water(records,x,L,RC)
    op=sp.Operator(s,profiles['rank5'],60)
    warm,_,_=op.solve()
    del op
    ref=sp.Operator(s,5.75/RC,144,16)
    mu,rho,_=ref.solve(warm,tol=1.e-11)
    del ref
    assert rho<=1.02e-11
    F={}
    coeff={}
    for name,profile in profiles.items():
        op=sp.Operator(s,profile,60)
        F[name]=op.force(mu)
        del op
        b=np.array([radial(profile,m,1.) for m in range(5)])
        order=0 if name=='single' else int(name[-1])
        assert np.max(abs(b[:min(5,order+1)]))<1.e-8
        b[:order+1]=0
        coeff[name]=138.93545764438198*np.cumprod([1.,1.,3.,5.,7.])*b/RC**np.arange(1,10,2)
    out=[]
    for axis in range(3):
        d=np.zeros_like(x)
        d[:,(axis+1)%3]=np.repeat(np.sin(2*np.pi*x[::3,axis]/L),3)
        for h in HS:
            count,inward,moments=sphere(s,mu,d,h)
            energies=[]
            sizes=[]
            for sign in [-1,1]:
                t=sp.Water(records,x+sign*h*d,L,RC)
                sizes.append(len(t.ij))
                np.testing.assert_allclose(t.d,s.d,rtol=0,atol=1.e-14)
                energies.append({name:sp.energy_fixed(t,p,mu,60) for name,p in profiles.items()})
                del t
            assert sizes[1]-sizes[0]==2*inward-count
            for name in profiles:
                e1,e2=[z[name] for z in energies]
                work=-2*h*np.sum(F[name]*d)
                jump=coeff[name]@moments
                out.append(dict(frame=j,axis='xyz'[axis],h_nm=h,profile=name,
                                crossings=count,inward=inward,Eminus=e1,Eplus=e2,
                                minus_force_work=work,defect=e2-e1-work,
                                jump=jump,remaining=e2-e1-work-jump))
    return out

def archived():
    with PATH.open() as f:return list(csv.DictReader(f))

def check(rows):
    assert len(rows)==len(set((v['frame'],v['axis'],v['h_nm'],v['profile']) for v in rows))==135
    for r in rows:
        a,b,w,k,j,d=[float(r[x]) for x in ['Eminus','Eplus','minus_force_work','defect','jump','remaining']]
        assert np.isclose(b-a-w,k,atol=1.e-10,rtol=0.)
        assert np.isclose(k-j,d,atol=1.e-11,rtol=0.)
        assert (r['profile']=='single')==(j!=0)
    return rows

def aggregate(rows):
    for h in HS:
        for k in ('single','rank4','rank5'):
            group=[v for v in rows if float(v['h_nm'])==h and v['profile']==k]
            assert len(group)==15
            rms=lambda u:float(np.sqrt(np.mean([float(v[u])**2 for v in group])))
            yield dict(h_nm=h,profile=k,frames=5,directions=3,
                       min_crossings=min(int(v['crossings']) for v in group),
                       max_crossings=max(int(v['crossings']) for v in group),
                       rms_work=rms('minus_force_work'),rms_defect=rms('defect'),
                       rms_jump=rms('jump'),rms_remaining=rms('remaining'))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    opt=parser.parse_args()
    with np.load(sp.A/'frames.npz',allow_pickle=False) as f:
        frames=[(int(j),x,float(B[0,0])) for x,B,j in zip(f['positions_nm'],f['box_vectors_nm'],f['indices'])]
    with tempfile.TemporaryDirectory() as tmp:
        lib=Path(tmp)/'pairs.so'
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC',
                        str(Path(sp.__file__).with_name('static_pairs.cpp')),'-o',str(lib)],check=True)
        result=[]
        with ProcessPoolExecutor(max_workers=opt.workers,initializer=prep,initargs=(lib,)) as pool:
            for group in pool.map(calculate,frames):
                result.extend(group)
                print('frame',group[0]['frame'],file=sys.stderr,flush=True)
    check(result)
    if opt.check:
        for orig,new in zip(check(archived()),result):
            for k in ('axis','profile','frame','crossings','inward'):assert orig[k]==str(new[k])
            assert float(orig['h_nm'])==new['h_nm']
            for k in ('minus_force_work','defect','jump','remaining'):
                np.testing.assert_allclose(float(orig[k]),new[k],rtol=1.e-5,atol=2.e-9)
    else:
        w=csv.DictWriter(sys.stdout,list(result[0]));w.writeheader();w.writerows(result)
    for row in aggregate(result):print(row,file=sys.stderr)

if __name__=='__main__':main()
