"""Scientific label-gate checks on synthetic data only; never annotate real sources."""
import tempfile
from pathlib import Path
import numpy as np
import road_label_review as review
from matched_common import save,sha
from robust_sources import partition, verify_history, SPEC


def rejects(action):
    try: action()
    except AssertionError: return
    raise AssertionError('Expected invalid label operation to fail')


def main():
    real_freeze=SPEC/'road_label_freeze.json'
    freeze_before=sha(real_freeze) if real_freeze.exists() else None
    source=np.zeros((32,32),np.uint8);source[8:16]=255;source[16:20]=85;source[20:24]=170
    polygon={'label':'from_flood_mask','points':[[0,0],[32,0],[32,32],[0,32]],'mask_checked':True}
    y=review.target_mask(source,[polygon],True)
    assert (y[:8]==0).all() and (y[8:16]==1).all() and (y[16:24]==255).all()
    assert (review.target_mask(source,[])==255).all(), 'Missing annotation must never mean clear'
    rejects(lambda:review.target_mask(source,[dict(polygon,mask_checked=False)],True))
    rejects(lambda:review.target_mask(source,[dict(polygon,points=[[-1,0],[32,0],[32,32]])]))
    rejects(lambda:review.target_mask(source,[dict(polygon,points=[[0,0],[32,32],[0,32],[32,0]])]))
    rejects(lambda:review.target_mask(source,[dict(polygon,label='clear'),dict(polygon,label='flooded')]))
    unknown=dict(polygon,label='unknown')
    assert (review.target_mask(source,[polygon,unknown])==255).all()
    assert (review.target_mask(source,[unknown,polygon])==255).all()
    original=review.WORK
    try:
        with tempfile.TemporaryDirectory() as tmp:
            review.WORK=Path(tmp);store=review.ReviewStore(demo=True)
            rejects(store.finalize)
            payload={'id':'DEMO:001','decision':'reviewed','reviewer':'software-fixture',
                     'identity_checked':True,'coverage_checked':True,
                     'polygons':[dict(polygon,points=[[80,20],[180,20],[180,360],[80,360]])]}
            rejects(lambda:store.submit(dict(payload,coverage_checked=False)))
            r=store.submit(payload)
            assert r['positive_pixels']==15000 and r['clear_pixels']==19000
            frozen=store.finalize();assert frozen['demo_only']
            rejects(lambda:store.submit(payload));rejects(store.finalize)
    finally: review.WORK=original
    tasks=partition()['tasks'];assert len(tasks)==97
    assert all(len({r['role'] for r in tasks if r['event_group']==t['event_group']})==1 for t in tasks)
    assert (sha(real_freeze) if real_freeze.exists() else None)==freeze_before, 'Synthetic checks changed real labels'
    result={'synthetic_mask_and_review_checks':'passed','real_annotations_created':False,
            'registered_candidates':len(tasks),'historical_files_unchanged':verify_history(),
            'checks':['unknown is ignore','review acknowledgement required','out-of-bounds and crossed geometry rejected',
                      'contradictory labels rejected','unknown overrides known','incomplete review cannot freeze',
                      'exact native pixel counts','frozen labels refuse edits','demo isolation','event-disjoint roles']}
    save(SPEC/'review_tool_verification.json',result);print(result)


if __name__=='__main__':main()
