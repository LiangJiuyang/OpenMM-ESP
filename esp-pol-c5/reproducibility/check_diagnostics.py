"""Audit the static post hoc controls without timing or fitting."""
from collections import defaultdict
import numpy as np
from audit_c5 import read
from selection_checks import readback
from origin_checks import archived,SHIFTS
from assignment_check import check_basis
from seven_cutoffs import screened

def concentrations():
    for m in (2,16,'weighted'):check_basis(m)
    records=read('assignment_checks')
    validation=read('assignment_validation')
    assert len(records)==140 and len(validation)==60
    norms=lambda v:np.asarray([float(v[h]) for h in ('multipole_force','dipole')])
    assert all(0<float(v['residual'])<1.01e-10 for v in records+validation)
    checks=[float(v['extra_work_check']) for v in records+validation if v['extra_work_check']]
    assert len(checks)==14 and max(checks)<2.e-8
    profiles=defaultdict(list)
    orig=screened()
    for v in records:
        r,n,f=round(float(v['rc_nm'])*10),int(v['N']),int(v['frame'])
        m=v['m']
        mode=v['assignment']
        assert (m=='0')==(mode=='P5')
        if mode=='P5':
            assert np.max(abs(norms(v)-orig['ESP',r,n,0]['common'][f-15][:2]))<2.5e-7
        profiles[(r,n,mode,m)].append(v)
    assert len(profiles)==28
    for k,a in sorted(profiles.items()):
        assert list(map(lambda r:int(r['frame']),a))==list(range(15,20))
        limits=np.max([norms(v) for v in a],axis=0)
        if k[2]=='P4_all':assert max(limits)>1e-4
        print(k,'initial',limits)
    for mode in ('P5','P4_mutual'):
        for n,name in ((90,'charge5'),(96,'rank5')):
            sel=[v for v in validation if v['fit']==name and v['assignment']==mode]
            assert len(sel)==15 and all(int(v['N'])==n for v in sel)
            assert [int(v['frame']) for v in sel[:5]]==list(range(15,20))
            assert [(int(v['seed']),int(v['ps'])) for v in sel[5:]]==[(i,j) for i in (498612,730219) for j in range(20,101,20)]
            if n==96:
                matches=profiles[6,n,mode,'0' if mode=='P5' else 'weighted']
                np.testing.assert_allclose([norms(v) for v in sel[:5]],[norms(v) for v in matches],rtol=1e-9)
            if n==90 and mode=='P5':
                matched=[[v['force'],v['dipole']] for v in readback() if v['fit']==name and v['N']==90]
                np.testing.assert_allclose([norms(v) for v in sel[5:]],matched,atol=1.e-11)
            a=np.asarray([norms(v) for v in sel])
            assert a.max()<=1.e-4
            print(n,name,mode,a[:5].max(0),a[5:].max(0))
    print('maximum directional check',max(checks))
def origins():
    data=archived()
    assert len(data)==125
    for t in data:
        value=t['fixed']**2+t['response']**2+2*t['fixed']*t['response']*t['cosine']
        assert abs(value-t['force']**2)<1e-19
        assert t['residual']<1.01e-10
    single=[v for v in data if v['scalar']=='single']
    assert len(single)==5
    print('single',single[0]['fifth_limit'],[max(row[k] for row in single)*1e5 for k in ('fixed','response','force','dipole')])
    for shift in SHIFTS:
        def select(n):
            a=[r for r in data if r['N']==n and tuple(r[k] for k in ('dx','dy','dz'))==shift]
            assert len(a)==15
            return a
        a,b=select(30),select(90)
        assert all(all(t[k]==s[k] for k in ['frame','seed','time_ps']) for t,s in zip(a,b))
        if not any(shift):
            for v,n in [(a,30),(b,90)]:
                orig=[r for r in read('static_particles') if r['grid']==str(n) and r['design']=='cutoff']
                fresh=[r for r in readback() if r['N']==n and r['fit']=='rank5']
                for x,y,z in [('force','force_RRMS','force'),('fixed','fixed_mu_force','fixed'),('dipole','mu_RRMS','dipole')]:
                    old=[float(t[y]) for t in orig]+[t[z] for t in fresh]
                    np.testing.assert_allclose([t[x] for t in v],old,atol=2.e-11)
        def diff(k):return np.array([t[k]-r[k] for t,r in zip(a,b)])
        fixed=diff('fixed')
        solved=diff('force')
        print('origin',shift,'reversals',sum(fixed*solved<0),'initial',sum((fixed*solved)[:5]<0),
              'minimum fixed',fixed.min(),'solved',solved.min(),solved.max(),'seed 2 at 60 ps',solved[12])
        for v in [a,b]:
            pct=[q['percent'] for q in v]
            print(v[0]['N'],'percent',min(pct),max(pct),'force / dipole misses',
                  [sum(t[key]>1.e-4 for t in v) for key in ('force','dipole')])
        if shift==SHIFTS[1]:
            u,v=a[12],b[12]
            print('ref shift',u['shifted_ref_force'],u['shifted_ref_dipole'],'difference',u['against_shifted_force']-v['against_shifted_force'])
if __name__=='__main__':
    concentrations()
    origins()
