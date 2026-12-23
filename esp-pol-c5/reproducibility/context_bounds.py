"""Bound the change between the two static evaluation orders for A and D.

The one-context vectors for A and D were not preserved. Both runs retained
their distances to the same mixed-precision output from the earlier search.
The full two-context vectors let us change the denominator and check the
distance independently. The original measurements are never modified.
"""
import numpy as np
import implementation_controls as ctrl

def norm(array):
    return np.linalg.norm(array.reshape(20,3,-1),axis=2)

def evaluation(filename,key):
    row,=[r for r in ctrl.records(filename)
          if r['kind']=='regression' and r['k']==key]
    return row

def evaluate():
    ctrl.validate_inputs()
    for key in ('A','D'):
        method,cutoff,grid,_=ctrl.SETTINGS[key]
        src=f'vectors/{method}.npz'
        prior=ctrl.load(ctrl.t.DATA/src)
        assert ctrl.t.hash_array(prior)==ctrl.t.readjson('provenance.json')['array_digests'][src]
        previous=norm(prior)
        one=evaluation('failed.jsonl',key)
        two=evaluation('measurements.jsonl',key)
        saved=ctrl.load_impl(key)[15:]
        a=np.asarray(one['previous'])
        b=norm(saved-prior)/previous
        assert a.shape==b.shape==(20,3)
        np.testing.assert_allclose(b,two['previous'],rtol=1.e-11,atol=0)
        assert one['passes'] and two['passes'] and not one['ok'] and two['ok']
        for rc,series in [(cutoff,'within'),(120,'common')]:
            ref=ctrl.load(ctrl.t.DATA/'vectors'/f'ref-{rc}.npz')
            assert ctrl.t.hash_array(ref)==ctrl.only('reuse')['sha256'][str(rc)]
            den=norm(ref)
            err=norm(saved-ref)
            e1=np.asarray(one[series])[15:]
            e2=err/den
            np.testing.assert_allclose(e2,two[series][15:],rtol=1.e-11,atol=0)
            # Bounds in output units. Keep the two common centres distinct.
            lower=abs(a-b)*previous
            upper=(a+b)*previous
            assert np.all(lower<=upper)
            assert np.all(abs(e1-e2)<=upper/den+1.e-14)
            assert np.all(lower/den<=e1+e2+1.e-14)
            for j in range(20):
                for k,output in enumerate(ctrl.t.metrics):
                    yield dict(arm=key,sequence=j+16,reference_nm=rc/100,
                      output=output,grid=grid,cutoff_nm=cutoff/100,
                      one_vs_prior=a[j,k],two_vs_prior=b[j,k],
                      prior_norm=previous[j,k],ref_norm=den[j,k],two_error_norm=err[j,k],
                      one_error=e1[j,k],two_error=e2[j,k],
                      lower_vs_reference=lower[j,k]/den[j,k],
                      upper_vs_reference=upper[j,k]/den[j,k],
                      lower_vs_error=lower[j,k]/err[j,k],
                      upper_vs_error=upper[j,k]/err[j,k],
                      error_upper=e2[j,k]+upper[j,k]/den[j,k])

if __name__=='__main__':
    entries=list(evaluate())
    assert len(entries)==240
    for arm in ('A','D'):
        group=[r for r in entries if r['arm']==arm]
        for name in ctrl.t.metrics:
            rows=[r for r in group if r['output']==name]
            q,=[r for r in rows if r['sequence']==26 and r['reference_nm']==1.20]
            print(arm,name,'#26 norm bounds divided by error, percent',
                q['lower_vs_error']*100,q['upper_vs_error']*100,
                'other max',100*max(r['upper_vs_error'] for r in rows if r['sequence']!=26),
                'max error bound',max(r['error_upper'] for r in rows))
        print('Actual maxima for two sequences',max(r['one_error'] for r in group),
              max(r['two_error'] for r in group))
