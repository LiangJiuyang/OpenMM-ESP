"""Compare the four recorded static checks on 20 later A-21k frames.

Each check ran on a different physical GPU. The logs do not independently
vary hardware and OpenMM context history. All numbers refer to saved
coordinates and previously recorded reference outputs.
"""
import numpy as np
import implementation_controls as c

def readings():
    run = c.t
    jobs = c.validate_inputs()['accounting']
    prior = run.readjson('provenance.json')
    assert prior['job'] == run.only('plan')['job']
    assert prior['sha256'] == run.sha(run.DATA/'measurements.jsonl')
    tests = run.validate_screen('holdout')
    run.vector_check()
    devices = [prior['device']] + [x['device'] for x in jobs]
    assert len({x['serial_digest'] for x in devices}) == 4
    assert len({x['driver'] for x in devices}) == 1
    assert {x['name'] for x in devices} == {'NVIDIA H100 PCIe'}
    refs = {str(v['k']): v['sha256'] for v in run.rows('reference', 'holdout')}
    files = ['failed.jsonl', 'failed2.jsonl', 'measurements.jsonl']
    for f in files:
        reuse, = (r for r in c.records(f) if r['kind']=='reuse')
        for number, digest in refs.items():
            assert reuse['sha256'][number] == digest
    for arm in 'AD':
        key = c.SETTINGS[arm]
        rows = [tests[key]]
        for f in files:
            item, = (r for r in c.records(f) if r['kind']=='regression' and r['k']==arm)
            assert item['passes']
            rows.append(item)
        for n,item in enumerate(rows):
            z = run.matrices(item)
            assert z.shape == (2,35 if n else 20,3)
            values = z[:,-20:,:]
            assert (values >= 0).all() and np.isfinite(values).all()
            for i,(which,rc) in enumerate([('matched',key[1]), ('common',120)]):
                for j,(force,dipoles,total) in enumerate(values[i]):
                    yield dict(run=['Search','Single','Split 1','Split 2'][n],
                       device_digest=devices[n]['serial_digest'], job=str(jobs[n-1]['job'] if n else prior['job']),
                       source='controls/'+files[n-1] if n else 'joint/measurements.jsonl',
                       method=key[0], grid=key[2], cutoff_nm=key[1]/100,
                       sequence=j+16, reference=which, reference_nm=rc/100,
                       force=force,dipoles=dipoles,joint=max(force,dipoles),total=total)

def summary(data):
    for run in ('Search','Single','Split 1','Split 2'):
        for method in ('PME','ESP'):
            a=[s for s in data if s['run']==run and s['method']==method]
            assert len(a)==len({(s['reference'],s['sequence']) for s in a})==40
            yield dict(run=run,method=method,
                       **{key:max(r[key] for r in a) for key in ('force','dipoles','joint','total')})

def paired_errors(data):
    """Compare on the same stored frame, after maximizing over both references."""
    for run in ('Search','Single','Split 1','Split 2'):
        for frame in range(16,36):
            out=dict(run=run,sequence=frame)
            for method in ('PME','ESP'):
                sub=[r for r in data if (r['run'],r['method'],r['sequence'])==(run,method,frame)]
                assert len(sub)==2 and {r['reference'] for r in sub}=={'matched','common'}
                out[method]=max(r['joint'] for r in sub)
            out['difference']=out['ESP']-out['PME']
            yield out

if __name__=='__main__':
    rows=list(readings())
    paired=list(paired_errors(rows))
    assert len(paired)==80 and all(r['PME']<r['ESP']<1.e-4 for r in paired)
    for tag in ('Search','Single','Split 1','Split 2'):
        gap=[r['difference'] for r in paired if r['run']==tag]
        print(tag,'ESP minus PME joint errors',min(gap),max(gap))
    assert len(rows)==320 and all(max(q['joint'],q['total'])<1.e-4 for q in rows)
    for r in summary(rows):
        print(r['run'],r['method'],*(round(r[k]*1.e5,5) for k in ('force','dipoles','joint','total')))
