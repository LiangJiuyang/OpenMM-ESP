"""Grid sizes, 50 ns energy traces, and post hoc response tests. No MD required."""
import numpy as np
from audit_c5 import R,energy,read,fft_decomposition
import origin_response as oc
import split_origin as so
def meshes():
    x=next(fft_decomposition())
    assert x['case']=='A-21k'
    for k in ('PME','ESP'):
        assert {int(a['grid']) for a in read('timing_metadata') if a['case']=='A-21k' and a['method']==k}=={x[k+'_grid']}
    h=R['hippo']['H-21k']
    pairs=[('AMOEBA','Coulomb',x['PME_grid'],x['ESP_grid'])]
    for tag in ('coulomb','dispersion'):
        pairs.append(('HIPPO',tag.capitalize(),h['pme_static'][tag+'_mesh'],h['esp_mesh'][tag+'_mesh']))
    for model,field,p,e in pairs:
        yield dict(model=model,interaction=field,PME_width=p,ESP_width=e,
                 PME_nodes=p**3,ESP_nodes=e**3,remaining_percent=(e/p)**3*100,
                 reduction_percent=(1-(e/p)**3)*100)
def benchmark_meshes():
    """AMOEBA at two mesh sizes, followed by the two HIPPO interactions."""
    from fixed_grid import stats
    base, coulomb, dispersion = meshes()
    scan, = (r for r in stats() if r['ESP_grid'] == 80)
    assert scan['PME_grid'] == base['PME_width'] == 147
    fine = dict(base, ESP_width=scan['ESP_grid'], ESP_nodes=scan['ESP_nodes'],
                remaining_percent=100*scan['ESP_nodes']/scan['PME_nodes'],
                reduction_percent=scan['reduction_percent'])
    yield from (base, fine, coulomb, dispersion)

def slopes():
    for arm,t,y,s,fit in energy():
        assert np.allclose(t,np.arange(50001)*.001)
        for n in [0,1,2,3,4,5]:
            a,b=(0,50) if n==0 else (10*n-10,10*n)
            j=(t>=a)&(t<=b)
            mt,q=np.polyfit(t[j],y[j],1)
            if not n:np.testing.assert_allclose(mt,s)
            sd=np.sqrt(np.mean((y[j]-(mt*t[j]+q))**2))
            yield dict(arm=arm,window='full' if n==0 else n,first_ns=a,last_ns=b,n=int(j.sum()),
                 slope_J_mol_atom_ns=mt,abs_slope=abs(mt),detrended_RMS_J_mol_atom=sd,
                 cell_RMS_kJ_mol=sd*21.48)
def thresholds():
    rows=so.archived()
    for r,n in so.choices:
        for name in so.order:
            m={}
            for g in ['aligned','staggered']:
                data=[v for v in rows if int(v['N'])==n and v['scalar']==name and v['geometry']==g]
                assert len(data)==35
                m[g]=[max(float(v[k]) for v in data) for k in ('force','dipole')]
            pairs={(v['stage'],int(v['frame']),v['geometry']):float(v['dipole'])
                   for v in rows if int(v['N'])==n and v['scalar']==name}
            assert len(pairs)==70
            reduced=sum(x<pairs[q,f,'aligned'] for (q,f,g),x in pairs.items() if g=='staggered')
            a,b=m['staggered'],m['aligned']
            assert max(a)<max(b)
            yield dict(N=n,rc_nm=r/100,scalar=name,force_staggered=a[0],dipole_staggered=a[1],
                   force_aligned=b[0],dipole_aligned=b[1],joint_lower_inclusive=max(a),
                   joint_upper_exclusive=max(b),relative_decrease_percent=100*(1-max(a)/max(b)),
                   dipole_decrease_percent=100*(1-a[1]/b[1]),changes_at_target=max(a)<=1.e-4<max(b),
                   frames=35,lower_dipole_frames=reduced)
def passing_intervals():
    """All nonnegative joint tolerances, including the 24 breakpoints, across 12 settings."""
    data=list(thresholds())
    left='joint_lower_inclusive'
    right='joint_upper_exclusive'
    endpoints=sorted({row[k] for row in data for k in (left,right)})
    assert len(data)==12 and len(endpoints)==24 and endpoints[0]>0
    def describe(v):
        return str(v['N'])+' '+v['scalar']
    for lo,hi in zip([0.0]+endpoints,endpoints+[None]):
        aligned=[describe(a) for a in data if a[right]<=lo]
        staggered=[describe(a) for a in data if a[left]<=lo]
        added=[describe(a) for a in data if a[left]<=lo<a[right]]
        assert set(staggered)==set(aligned)|set(added)
        assert len(added)==len(staggered)-len(aligned)
        yield dict(target_inclusive=lo,upper_exclusive=hi,aligned=len(aligned),
                   staggered=len(staggered),gain=len(added),newly_passing=', '.join(added),
                   contains_test_target=lo<=1.e-4 and (hi is None or hi>1.e-4))

def evaluate(rows,tolerance=1.e-4):
    for r in rows:
        a,b,c,v=[float(r[k]) for k in ['permanent','coupling','cosine','dipole']]
        assert min(a,b)>0 and -1<=c<=1
        value=(tolerance**2-a*a-b*b)/(2*a*b)
        norm=np.hypot(a,b)
        assert (c<=value)==(v<=tolerance)
        assert np.isclose(np.sqrt(a*a+b*b+2*a*b*c),v,atol=1.e-14,rtol=1.e-9)
        yield dict(**r,cosine_limit=value,uncorrelated=norm,margin=value-c,
                   below_target=v<=tolerance,needs_cancellation=norm>tolerance,
                   below_by_triangle=a+b<=tolerance)

def summarize(rows):
    for (n,label,geom) in sorted(set((int(a['N']),a['scalar'],a['geometry']) for a in rows)):
        values=[r for r in rows if int(r['N'])==n and r['scalar']==label and r['geometry']==geom]
        report=dict(N=n,scalar=label,geometry=geom,n=len(values))
        for name in ('permanent','coupling','cosine','dipole','cosine_limit','uncorrelated','margin'):
            x=np.array([float(r[name]) for r in values])
            report[name+'_min']=x.min()
            report[name+'_max']=x.max()
        for name in ('below_target','needs_cancellation','below_by_triangle'):
            report[name]=sum(r[name] for r in values)
        yield report

if __name__=='__main__':
    for x in benchmark_meshes():print(x)
    for x in slopes():
        if x['window']=='full':print(x)
    tests=list(passing_intervals())
    assert len(tests)==25 and max(v['gain'] for v in tests)==2
    assert sum(v['gain']==2 for v in tests)==4
    assert [v['newly_passing'] for v in tests if v['contains_test_target']]==['90 charge']
    test=list(thresholds())
    assert sum(x['changes_at_target'] for x in test)==1
    assert len(list(evaluate(oc.archived())))==280
    assert len(list(evaluate(so.archived())))==840
    print('Verified grid counts, full trajectories and blocks, alignment thresholds and angle conditions.')
