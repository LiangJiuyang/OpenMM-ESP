"""Energy drift versus fit duration using existing 1 ps output.
These overlapping fits are descriptive and reuse one trace per arm.
"""
import numpy as np
from audit_c5 import energy

def fits(t,y):
    # The intercept is unrestricted. Sum around each interval midpoint.
    x=np.arange(len(t),dtype=np.int64)
    np.testing.assert_allclose(t,x/1000,atol=1.e-11,rtol=0)
    assert len(x)==50001
    sy=np.concatenate(([0.],np.cumsum(y)))
    sxy=np.concatenate(([0.],np.cumsum(y*x)))
    for ns in range(1,51):
        n=1000*ns+1
        coeff=(sxy[n:]-sxy[:-n]-(x[:len(t)-n+1]+.5*(n-1))*(sy[n:]-sy[:-n]))
        slope=coeff*(12000./(n*(n*n-1)))
        assert len(slope)==50001-1000*ns
        # Check every extremum used in the plot by direct fitting of samples.
        for j in set([0,len(slope)-1,np.argmax(slope),np.argmin(slope),
                      np.argmax(abs(slope)),np.argmin(abs(slope))]):
            part=slice(j,j+n)
            p,q=np.polynomial.polynomial.polyfit(t[part],y[part],1)
            np.testing.assert_allclose(q,slope[j],rtol=0,atol=2.e-9)
        yield ns,slope

def summary():
    for arm,t,y,full,fit in energy():
        for ns,d in fits(t,y):
            a=abs(d)
            if ns==50:np.testing.assert_allclose(d[0],full,rtol=0,atol=2.e-10)
            yield dict(arm=arm,ns=ns,fit_count=len(d),samples=ns*1000+1,
                min_slope=d.min(),median_slope=np.median(d),max_slope=d.max(),
                min_abs=a.min(),median_abs=np.median(a),max_abs=a.max(),
                min_abs_start_ps=int(a.argmin()),max_abs_start_ps=int(a.argmax()),
                first_slope=d[0],last_slope=d[-1])

def intervals(rows):
    for model in ['A','H']:
        for ns in range(1,51):
            p,e=[next(r for r in rows if r['arm']==model+'_'+m and r['ns']==ns) for m in ['PME','ESP']]
            assert p['fit_count']==e['fit_count']
            yield dict(model=model,ns=ns,n_per_arm=p['fit_count'],
                   min_PME=p['min_abs'],max_PME=p['max_abs'],min_ESP=e['min_abs'],max_ESP=e['max_abs'],
                   gap_in_abs_drift=p['min_abs']-e['max_abs'],
                   ESP_below_all=e['max_abs']<p['min_abs'],PME_below_all=p['max_abs']<e['min_abs'])

if __name__=='__main__':
    r=list(summary())
    assert len(r)==200
    for row in intervals(r):
        if row['ns'] in (10,13,14,15,20,25,40,45,46,50):print(row)
    print('Verified all extrema against direct fits.')
