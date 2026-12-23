"""Retrospective coverage of existing scans and implementation checks.
No change in search rules. Compare the numerical error threshold separately
within each experiment and never combine timings between protocols.
"""
import numpy as np
import fixed_grid
import joint_tuning as j
import seven_cutoffs as s
import implementation_controls as c

def coverage():
    benchmark, = [r for r in fixed_grid.stats() if r['ESP_grid']==80]
    threshold=benchmark['PME_max_joint']
    auto_beta,={float(r['alpha_inv_nm'])*float(r['rc_nm'])
               for r in fixed_grid.read('timing_metadata')
               if r['case']=='A-21k-N80' and r['method']=='PME'}
    for name,size,initial,formal,pilots,later in [
        ('Seven cutoffs',10,s.screened(),s.rebuild()[0],s.group('timing','pilot'),s.screened('holdout')),
        ('Refinement',100,j.validate_screen('initial'),j.times(),j.bykey('timing','pilot'),j.validate_screen('holdout'))]:
        beta=(s if size==10 else j).only('plan')['beta']
        assert max(beta)<auto_beta
        peaks={k:j.matrices(z)[:,:,:2].max() for k,z in initial.items()}
        for k,z in sorted(initial.items()):
            same=[p for p in peaks if p[:2]==k[:2]]
            best=peaks[k]==min(peaks[p] for p in same)
            largest=k[2]==max(p[2] for p in same)
            if k[0]=='PME' and best:
                assert largest and (size==100 or beta[k[3]]==max(beta))
            v=j.matrices(z)
            assert v.shape==(2,5 if size==10 else 15,3)
            rc=k[1]/size
            if rc==1.20:
                np.testing.assert_array_equal(v[0],v[1])
            f,u,t=v.max(axis=(0,1))
            times=formal.get(k)
            yield dict(search=name,method=k[0],cutoff_nm=rc,grid=k[2],index=k[3],
                     PME_beta=beta[k[3]] if k[0]=='PME' else None,
                     automatic_PME_beta=auto_beta,
                     largest_grid_at_cutoff=largest,least_joint_error_at_cutoff=best,
                     frames=v.shape[1],reference_cutoffs=1 if rc==1.20 else 2,
                     max_force=f,max_dipoles=u,max_total=t,max_joint=max(f,u),
                     benchmark=threshold,below_benchmark=max(f,u)<threshold,
                     pilot_ms=pilots[k]['ms'] if k in pilots else None,
                     formal_blocks=0 if times is None else len(times),
                     mean_ms=None if times is None else np.mean(times),
                     later_frames=0 if k not in later else len(later[k]['common']),
                     later_joint=None if k not in later else max(j.maxima(later[k])[:2]))
def paired():
    errors={k:j.matrices(v)[:,:,:2].max(axis=(0,2))
            for k,v in c.indexed('regression').items()}
    for i in range(35):
        yield dict(sequence=i+1,stage='screen' if i<15 else 'later',
                   **{arm:errors[arm][i] for arm in c.ARMS})

if __name__=='__main__':
    rows=list(coverage())
    assert len(rows)==176
    high=[q for q in rows if q['below_benchmark']]
    assert len(high)==6 and all(q['method']=='ESP' and q['search']=='Seven cutoffs' for q in high)
    timed,=[q for q in high if q['formal_blocks']]
    assert timed['later_frames']==10 and timed['later_joint']<timed['benchmark']
    for q in high: print(q['cutoff_nm'],q['grid'],q['max_joint'],q['mean_ms'],q['later_joint'])
    p=list(paired())
    assert all(q['F']<q['G']<q['D'] and q['F']<q['A']<q['D'] for q in p)
    for k in c.ARMS:
        print(k,min(q[k] for q in p),max(q[k] for q in p))
