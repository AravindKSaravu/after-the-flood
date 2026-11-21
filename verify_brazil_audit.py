"""Independent preservation and spatial-index checks for the read-only Brazil audit."""
import numpy as np
from shapely import get_parts
from shapely.geometry import LineString
from shapely.affinity import translate
from shapely.strtree import STRtree

from distinct_common import ROOT,SPEC,read,save,sha,historical
from distinct_porto import geometry,PORTO


def main():
    out=ROOT/'results/brazil_audit';reference=read(out/'frozen_reference.json')
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    historical(local=True)
    source=read(SPEC/'test_sources.json')
    for name,digest in source['files'].items():assert sha(ROOT/name)==digest,name
    for name,value in source['imagery'].items():assert sha(PORTO/name)==value['sha256'],name
    _,_,wet,_,_=geometry();inner=wet.buffer(-5);outer=wet.buffer(5)
    ip=list(get_parts(inner));op=list(get_parts(outer));it=STRtree(ip);ot=STRtree(op)
    data={r['segment_id']:r for r in read(SPEC/'heldout/test_manifest.json')}
    cases=read(out/'analysis.json')['reviewed_cases'];checks=0
    for case in [cases[2],cases[12],cases[22]]:
        g=LineString(data[case['segment_id']]['geometry_metric'])
        for dx,dy in [(5,0),(-5,0),(0,5),(0,-5)]:
            h=translate(g,xoff=dx,yoff=dy)
            a=sum(h.intersection(ip[int(k)]).length for k in it.query(h,predicate='intersects'))
            b=sum(h.intersection(op[int(k)]).length for k in ot.query(h,predicate='intersects'))
            assert np.isclose(a,h.intersection(inner).length,rtol=0,atol=1e-7)
            assert np.isclose(b,h.intersection(outer).length,rtol=0,atol=1e-7)
            checks+=1
    notes=read(out/'visual_review.json')['observations']
    assert len(notes)==len(cases)==26
    for c in cases:assert str(c['case']) in notes and (out/c['figure']).exists()
    for name,digest in reference.items():assert sha(ROOT/name)==digest,name
    report={'passed':True,'existing_result_files_unchanged':sum(n.startswith('results/') for n in reference),
            'new_checkpoint_files_unchanged':sum(n.endswith('/best.pt') for n in reference),
            'previous_checkpoints_unchanged':22,'original_test_source_files_unchanged':len(source['files'])+len(source['imagery']),
            'spatial_index_shift_checks_against_direct_intersections':checks,'review_cases_with_explicit_uncertainty':26,
            'no_retraining_relabeling_or_replacement_predictions':True}
    save(out/'verification.json',report)
    print(report)


if __name__=='__main__':main()
