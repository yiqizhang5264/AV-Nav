import io,json,math,sys,unittest
from pathlib import Path
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_sector_review as s


def plan(d):
    candidates=[s.Station((i*d,0.),angle,1.,.05,True) for i,angle in enumerate([-30.,0.,30.])]
    return s.make_plan('case','track','toilet',2,80,[(-30.,30.)],lambda a:1.,candidates)


def capture(p):
    out=[]
    for i,slot in enumerate(p.representatives):
        rgb=Image.new('RGB',(640,480),(5,70,100+i))
        buf=io.BytesIO()
        rgb.save(buf,format='PNG')
        out.append(dict(uid=p.uid,track_id=p.track_id,round_id=p.round_id,plan_key=p.key,
                        valid=True,revalidated=True,designated=True,station=slot,
                        t=p.t0+i,pose=[*p.goals['ABC'.index(slot)].xy,0.,-30.],
                        bbox=[10,10,90,90],rgb_sha256=s.sha(rgb.tobytes()),png=buf.getvalue()))
    return out


class SectorTest(unittest.TestCase):
    def test_disjoint(self):
        self.assertEqual(s.reference_angles([(-70,-40),(10,30)]),(-70,-45,30))
        self.assertEqual(s.reference_angles([(160,200)]),(160,180,200))
        with self.assertRaises(ValueError):s.reference_angles([])
        with self.assertRaises(ValueError):s.reference_angles([(-80,5),(-4,1)])
        with self.assertRaises(ValueError):
            s.make_plan('a','b','chair',1,4,[(0,1)],lambda a:1,[s.Station((0,0),0,1,.02,False)])

    def test_no_chaining_and_boundary(self):
        self.assertEqual(len(plan(.2).groups),2)
        self.assertEqual(len(plan(.25).groups),3)
        self.assertEqual(len(plan(.07).groups),1)

    def test_exact_k(self):
        for n,p in enumerate(map(plan,[.05,.2,.40]),1):
            payload=s.request(p,p.key,capture(p),'mock')
            self.assertEqual(len(payload['messages']),1)
            parts=payload['messages'][0]['content']
            self.assertEqual(sum(x['type']=='image_url' for x in parts),n)
            self.assertEqual(sum(x.startswith('view_') for x in s.schema(n)['required']),n)
            self.assertIn('single-view' if n==1 else 'same physical instance',parts[0]['text'])

    def test_rejects_missing_retired_duplicate_and_accidental(self):
        p=plan(.4)
        views=capture(p)
        for bad in (views[:1],views[:-1],[views[1],views[0],views[2]]):
            with self.assertRaises(ValueError):s.request(p,p.key,bad,'mock')
        with self.assertRaises(ValueError):s.request(p,'old',views,'mock')
        for attrs in [dict(valid=False),dict(revalidated=False),dict(designated=False),
                      dict(pose=[.17,0.,0.,0.]),dict(round_id=1),dict(track_id='other'),
                      dict(png=views[0]['png'],rgb_sha256=views[0]['rgb_sha256'])]:
            bad=[views[0],dict(views[1],**attrs),views[2]]
            with self.assertRaises(ValueError):s.request(p,p.key,bad,'mock')

    def test_association(self):
        def reply(k,a):
            doc=dict.fromkeys(s.schema(k)['required'],'visible')
            doc.update(association=a,verdict='positive')
            return dict(model='mock',choices=[dict(finish_reason='stop',message=dict(content=json.dumps(doc)))])
        self.assertEqual(s.parse(reply(1,'single'),'mock',plan(.05))['association'],'single')
        with self.assertRaises(ValueError):s.parse(reply(1,'same'),'mock',plan(.05))
        for a in ['different','uncertain']:
            self.assertEqual(s.parse(reply(2,a),'mock',plan(.2))['verdict'],'unknown')
        self.assertEqual(s.parse(reply(3,'same'),'mock',plan(.4))['verdict'],'positive')
