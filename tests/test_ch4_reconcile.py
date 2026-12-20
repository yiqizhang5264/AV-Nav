from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_reconcile as r


class Corrections(unittest.TestCase):
    def test_disjoint_state(self):
        import ast
        def writes(name):
            source=Path(r.__file__).with_name(name+'.py').read_text(encoding='utf8')
            return {a.attr for a in ast.walk(ast.parse(source)) if isinstance(a,ast.Attribute)
                    and isinstance(a.value,ast.Name) and a.value.id=='self' and isinstance(a.ctx,ast.Store)}
        attrs=writes('ch4_reconcile')
        self.assertIn('_pending_reconciliation',attrs)
        for name in ('ch4_axis90_live','ch4_evidence','ch4_sector_live','ch4_birth'):
            self.assertFalse(attrs & writes(name))

    @staticmethod
    def sample(t,x,offset,vote):
        u = np.arange(640)[None,:]
        v = np.arange(480)[:,None]
        mask = (np.abs(u-320-offset+x*200)<44)&(np.abs(v-240)<50)
        return dict(t=t,vote=vote,idx=offset,view=dict(pose=np.array([x,0.,0.]),axes=np.eye(3),
             depth=np.full((480,640),2.),mask=mask,f=400.))

    def test_opposition(self):
        old = [self.sample(1,0,i,'yes') for i in (-90,90)]
        cur = [self.sample(2,.25,-90,'no'),self.sample(2,.25,90,'yes')]
        oldpt = np.array([-.45,0])
        cert = r.reconcile(old,cur,oldpt)
        self.assertIsNotNone(cert)
        recent=r.recent_cloud(cert)
        self.assertTrue(np.array_equal(recent[:,:3],cert['latest']))
        self.assertTrue((recent[:,3]==1).all())
        self.assertIsNone(r.recent_cloud(dict(cert,opposed=cert['latest'])))
        cloud = np.vstack([cert['opposed'][::9],cert['preferred'][::9]])
        result = r.restrict(cloud,cert,oldpt)
        self.assertTrue((result[:,0]>0).all())
        self.assertIsNone(r.restrict(cloud,cert,-oldpt))
        self.assertIsNone(r.restrict(cloud[:4],cert,oldpt))
        self.assertIsNone(r.reconcile(old,cur,-oldpt))
        self.assertIsNone(r.reconcile(old[1:],cur,oldpt))
        self.assertIsNone(r.reconcile(old,cur[:1],oldpt))
        self.assertIsNone(r.reconcile(old,[cur[0],dict(cur[0],vote='yes')],oldpt))
        self.assertIsNone(r.reconcile(old,[dict(old[0],vote='no'),old[1]],oldpt))
