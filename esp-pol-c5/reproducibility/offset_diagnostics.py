"""Whole-box error decomposition for the archived 420 grid pairs, Note S5.

The quadrature value sets a cross term to zero algebraically. It is not an
additional field solution. All comparisons use the same 0.90 nm CPU reference.
"""
from collections import defaultdict
import math
import split_origin

TARGET = 1.0e-4

def paired():
    raw = split_origin.archived()
    key = lambda v: (v['stage'],int(v['frame']),int(v['N']),v['scalar'],v['geometry'])
    data = {key(v): v for v in raw}
    assert len(data) == len(raw) == 840
    def stats(v):
        p,z = (float(v[s])/TARGET for s in ('permanent','coupling'))
        c = float(v['cosine'])
        f,d = (float(v[s])/TARGET for s in ('force','dipole'))
        cross = 2*p*z*c
        q = math.hypot(p,z)
        assert math.isclose(q*q+cross,d*d,rel_tol=2e-10,abs_tol=1e-12)
        return f,d,q,cross
    for (stage,frame,n,k,g),a in sorted(data.items()):
        if g!='aligned':
            continue
        b = data[stage,frame,n,k,'staggered']
        assert a['rc_nm']==b['rc_nm']
        f0,d0,q0,c0 = stats(a)
        f1,d1,q1,c1 = stats(b)
        assert c0>0 and c1!=0
        yield dict(stage=stage,frame=frame,N=n,rc_nm=float(a['rc_nm']),scalar=k,
                   F_aligned=f0,F_staggered=f1,dipole_aligned=d0,dipole_staggered=d1,
                   quadrature_aligned=q0,quadrature_staggered=q1,
                   cross_aligned=c0,cross_staggered=c1,negative_cross=c1<0,
                   improved=d1<d0,lower_positive=d1<d0 and c1>0,lower_negative=d1<d0 and c1<0,
                   passes_aligned=max(f0,d0)<=1,passes_staggered=max(f1,d1)<=1,
                   needs_negative=d1<=1<q1)

def groups(rows):
    data = defaultdict(list)
    for r in rows:
        data[r['N'],r['scalar']].append(r)
    for (n,k),m in sorted(data.items()):
        assert len({(v['stage'],v['frame']) for v in m}) == len(m) == 35
        take = lambda f: [r[f] for r in m]
        yield dict(N=n,rc_nm=m[0]['rc_nm'],scalar=k,pairs=len(m),
                   improved=sum(take('improved')),lower_positive=sum(take('lower_positive')),
                   lower_negative=sum(take('lower_negative')),
                   higher=sum(r['dipole_staggered']>r['dipole_aligned'] for r in m),
                   needs_negative=sum(take('needs_negative')),
                   joint_aligned=sum(take('passes_aligned')),joint_staggered=sum(take('passes_staggered')),
                   min_quadrature=min(take('quadrature_staggered')),max_quadrature=max(take('quadrature_staggered')),
                   max_dipole=max(take('dipole_staggered')))

if __name__=='__main__':
    x = list(paired())
    g = list(groups(x))
    assert len(x)==420 and len(g)==12
    assert all(r['F_staggered']<r['F_aligned'] for r in x)
    for name,expected in [('lower_negative',324),('lower_positive',82),('higher',14),('needs_negative',35)]:
        assert sum(r[name] for r in g)==expected
    for r in g:
        assert r['lower_positive']+r['lower_negative']==r['improved']==35-r['higher']
        changed = r['N']==90 and r['scalar']=='charge'
        assert bool(r['needs_negative'])==changed
        assert (r['joint_staggered']-r['joint_aligned'])==35*int(changed)
        print(r['N'],r['scalar'],r['lower_negative'],r['lower_positive'],r['higher'],r['needs_negative'])
