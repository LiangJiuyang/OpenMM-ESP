"""Paired whole-box checks for Fig. 5a,b and the 2 ns energy provenance in Note S8.
Run from the archive root with python3 reproducibility/window_origin.py.
"""
import json
import numpy as np
import cross_width as cw
import split_origin as so
from audit_c5 import DIR, R, energy
from endpoint_test import radial, experiment
from origin_checks import single

layouts=('five','aligned','staggered')
metrics=('force','dipole')

def pairs():
    base={(int(r['N']),r['scalar'],int(r['snapshot']),int(r['uu'])):r for r in cw.archived()}
    shifts={(int(r['N']),r['scalar'],int(r['frame']),r['geometry']):r
            for r in so.archived() if r['stage']=='screen'}
    assert len(base)==len(shifts)==360
    for rc,n in cw.choices:
        for fit in cw.order:
            for j in range(15):
                k=(n,fit,j)
                ref=base[k+(5,)]
                native=base[k+(4,)]
                pos=[ref,shifts[k+('aligned',)],shifts[k+('staggered',)]]
                assert [float(row['delta4']) for row in pos[1:]]==[.5,0.]
                assert all(float(row['rc_nm'])==rc/100 and row['beta']==ref['beta']
                           for row in [native,*pos])
                np.testing.assert_allclose([float(native[m]) for m in metrics],
                                           [float(pos[-1][m]) for m in metrics],atol=3.e-10,rtol=1.e-5)
                v=dict(rc_nm=rc/100,N=n,scalar=fit,screen_index=j,archive_frame=ref['frame'],
                       seed=ref['seed'],time_ps=ref['ps'])
                for tag,row in zip(layouts,pos):
                    for m in metrics:
                        v[m+'_'+tag]=float(row[m])
                yield v

def maxima(rows):
    fit=experiment('controls')
    cutoff={'single':float(radial(single(),5,1.))}
    for name in ('rank','charge'):
        cutoff[name]=float(radial(fit[name+'5'],5,1.))
        assert abs(cutoff[name])<2.e-9
    for r,n in cw.choices:
        for key in cw.order:
            sub=[v for v in rows if v['N']==n and v['scalar']==key]
            assert len(sub)==15
            out=dict(rc_nm=r/100,N=n,scalar=key,frames=len(sub),radial5_at_cutoff=cutoff.get(key))
            for tag in layouts:
                for m in metrics:
                    q=m+'_'+tag
                    out[q]=max(v[q] for v in sub)
            for m in metrics:
                for a,b in [('aligned','five'),('staggered','aligned'),('staggered','five')]:
                    out[m+'_'+a+'_below_'+b]=sum(v[m+'_'+a]<v[m+'_'+b] for v in sub)
            # Take the larger of the two relative errors before testing the
            # threshold. The outputs need not peak on the same configuration.
            for tag in layouts:
                out['joint_'+tag]=max(out[m+'_'+tag] for m in metrics)
                out['pass_'+tag]=out['joint_'+tag]<=1.e-4
            five,aligned,staggered=(out['joint_'+tag] for tag in layouts)
            assert five<staggered<aligned
            out['joint_penalty_recovered_pct']=100*(aligned-staggered)/(aligned-five)
            def peak(v,tag):
                return max(v[m+'_'+tag] for m in metrics)
            for tag in ('five','aligned'):
                out['joint_staggered_below_'+tag]=sum(peak(v,'staggered')<peak(v,tag) for v in sub)
            yield out

def reuse():
    # Units below are J mol^-1 ns^-1 per atom. The short HIPPO table entries
    # are defined by the first 2 ns of the long records, unlike the other
    # common-volume HIPPO segments in c5_results.json.
    pme=json.loads((DIR.parent/'amoeba_full_c5.json').read_text())['nve']['historical_PME']
    for arm,t,y,slope,_ in energy():
        key,method=arm.split('_')
        short=float(np.polyfit(t[:2001],y[:2001],1)[0])
        reported=short
        if key=='A':
            v=R['a21_segments']['NVE']['drift_'+method]
            assert v['samples']==2001 and v['duration_ns']==2
            reported=v['drift_kJ_mol_ns_atom']*1000
            if method=='PME':
                np.testing.assert_allclose(y[:2001]*21.48,pme['energy_change_kJ_mol'],atol=1.e-8,rtol=0)
                assert abs(short-reported)<1.e-9
                status='Same 2001 energy changes, verified against historical PME'
            else:
                assert abs(short-reported)>.80
                status='Different record, AMOEBA short segment'
        else:
            status='First 2001 samples by construction'
        yield dict(arm=arm,short_record=reported,long_first_2ns=short,full_50ns=float(slope),overlap=status)

if __name__=='__main__':
    data=list(pairs())
    summary=list(maxima(data))
    assert len(data)==180 and len(summary)==12
    for v in summary:
        print(v['N'],v['scalar'],*(round(v[m+'_'+tag]*1.e4,3) for tag in layouts for m in metrics))
    assert [sum(v['pass_'+t] for v in summary) for t in layouts]==[8,4,5]
    for k in (q for q in summary[0] if '_below_' in q):
        print(k,sum(v[k] for v in summary))
    for row in reuse():
        print(row)
