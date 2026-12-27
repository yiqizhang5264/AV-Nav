import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_blind_review as b

class BlindTest(unittest.TestCase):
    def test_independent(self):
        def mock(target,n):
            p=[dict(type='text',text='Find '+target+' in the other mask. [{"views": [1, 2], "matched_cells_min": 33, "agreement_min": 0.7}]')]
            for i in range(n):
                p.extend([dict(type='text',text=json.dumps(dict(view=i+1,pose=[0]*4,bbox=[1,2,3,4]))),
                          dict(type='image_url',image_url=dict(url='data:image/png;base64,xyz'))])
            return b.blind(dict(model='qwen',messages=[dict(content=p)],target=target))
        for k in [1,2]:
            self.assertEqual(mock('bed',k),mock('vase',k))
            self.assertNotIn('vase',json.dumps(mock('vase',k)))
    def test_compare(self):
        for c,g,r in [('armchair','chair','positive'),('sofa','couch','positive'),('bedroom','bed','unknown'),
                      ('dining table','bed','negative'),('flat screen tv','tv','positive'),('armchair','couch','negative'),
                      ('sofa bed','bed','unknown'),('TV stand','tv','unknown')]:
            a=dict(category=c,evidence='sufficient',conflict='no')
            self.assertEqual(b.match(a,g),r)
            self.assertEqual(b.match(dict(a,conflict='yes'),g),'unknown')
            self.assertEqual(b.match(dict(a,evidence='insufficient'),g),'unknown')
