"""Replay the controller branch boundary, never simulate the subsequent navigation."""
from types import SimpleNamespace
from unittest.mock import patch
import ch4_review_guard as guard
import ch4_sector_live as sector
import ch4_evidence
import ch4_assoc_policy

def replay(r,gate):
    assert gate in ('positive','negative','unknown')
    m=r['meta']
    ctr=object.__new__(guard.Controller)
    assert type(ctr).accept_station is ch4_evidence.Controller.accept_station
    assert type(ctr).verify is ch4_assoc_policy.Controller.verify
    views=m['views']
    order=m['prefix']
    assert bool(order)==m['early']
    ctr.track=views[0]['name'].split('_')[0]
    ctr.plan_doc=SimpleNamespace(key=None)  # only logging at this boundary
    ctr.round=int(views[0]['name'].split('_')[1].lstrip('r'))
    tracer=[]
    def assess(photos,prefix_order=None):
        assert photos==views and order==prefix_order
        return None if gate=='positive' else 'semantic_'+gate
    ctr.assess=assess
    ctr.log=lambda name,**kw:tracer.append(name)
    ctr.begin_dock=lambda:'approach'
    ctr.finish=lambda reason:'finish_'+reason
    if not order:
        ctr.exposures=views[:]
        return ctr.verify()
    ctr.exposures=views[:-1]
    ctr.station_order=order
    assert [w['station']for w in views]+m['remaining']==list(order)
    ctr.queue=[views[-1]['station']]+list(m['remaining'])
    # Stop the test when it reaches the ordinary station handling, before
    # orientation updates, route changes, actual motor commands or new images.
    with patch.object(sector.Controller,'accept_station',return_value='normal_station') as nxt:
        ans=ctr.accept_station(views[-1])
        if gate=='positive':
            assert not nxt.called and tracer==['early_confirmed']
        else:
            nxt.assert_called_once_with(views[-1])
            assert tracer==['early_deferred']
        return ans
