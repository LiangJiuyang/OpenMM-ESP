"""Retrospective diagnostic for Fig. 6a,b, no parameter selection.
Estimate squared whole-box errors (relative to the target squared)
from 15 screen frames at the staggered and three one-axis geometries.
Check predictions on 20 later frames, then change the common origin.
"""
import csv
import sys
import math
from statistics import mean
from relative_origin import archived as offsets
from origin_response import archived as translations

def axes(v):
    return ''.join(k for k in 'xyz' if float(v['d'+k])==0.5)

def coefficients(r):
    for name in ('force','dipole'):
        def power(s):
            group=[(float(v[name])*1.e4)**2 for v in r if v['stage']=='screen' and axes(v)==s]
            assert len(group)==15
            return mean(group)
        base=power('')
        yield dict(output=name,base=base,**{k:power(k)-base for k in 'xyz'})

def comparisons(r,t):
    for c in coefficients(r):
        for kind,rows in [('fixed',r),('translated',t)]:
            for v in rows:
                if v['stage']!='later':
                    continue
                if kind=='fixed':
                    s=axes(v)
                    shift5=0.
                    shift4=','.join(v['d'+k] for k in 'xyz')
                else:
                    shift5=float(v['delta5'])
                    if not shift5:
                        continue   # duplicates the two endpoint geometries above
                    s='xyz' if v['geometry']=='aligned' else ''
                    shift4=','.join([v['delta4']]*3)
                estimate=math.sqrt(c['base']+sum(c[k] for k in s))
                measured=float(v[c['output']])*1.e4
                yield dict(output=c['output'],origin=kind,frame=int(v['frame']),
                    delta5=shift5,delta4_xyz=shift4,aligned=s or 'none',
                    estimate=estimate,measured=measured,
                    abs_diff=abs(estimate-measured),predicted_pass=estimate<=1.,
                    observed_pass=measured<=1.,agreement=(estimate<=1.)==(measured<=1.))

def summary(rows):
    for name in ('force','dipole'):
        for kind in ('fixed','translated'):
            group=[v for v in rows if v['output']==name and v['origin']==kind]
            assert len(group)==(160 if kind=='fixed' else 120)
            yield dict(output=name,origin=kind,cases=len(group),
                max_abs_diff=max(v['abs_diff'] for v in group),
                agreement=sum(v['agreement'] for v in group),
                false_pass=sum(v['predicted_pass'] and not v['observed_pass'] for v in group),
                false_fail=sum(not v['predicted_pass'] and v['observed_pass'] for v in group))

if __name__=='__main__':
    rows=list(comparisons(offsets(),translations()))
    results=list(summary(rows))
    table=csv.DictWriter(sys.stdout,fieldnames=list(results[0]))
    table.writeheader()
    table.writerows(results)
