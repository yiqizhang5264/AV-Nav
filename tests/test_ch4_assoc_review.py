import unittest
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_assoc_review as r
from ch4_sector_review import schema


class Review(unittest.TestCase):
    def test_semantics(self):
        prompt='Inspect the object. Check the same physical instance across views. Describe visible evidence.'
        original=dict(messages=[dict(content=[dict(text=prompt),dict(image_url='fixed')])],
                      response_format=dict(json_schema=dict(schema=schema(3))))
        g=dict(status='linked',edges={'A__B':'pass'},details={
            'A__B':dict(matched_voxels=122,agreement=.71),'B__A':dict(matched_voxels=68,agreement=.82)})
        b=r.variant(original,'linked_semantics',g)
        self.assertIn('68',b['messages'][0]['content'][0]['text'])
        self.assertEqual(original['messages'][0]['content'][0]['text'],prompt)
        self.assertEqual(original['messages'][0]['content'][1:],b['messages'][0]['content'][1:])
        self.assertNotIn('association',b['response_format']['json_schema']['schema']['required'])
        answer={k:'observed' for k in b['response_format']['json_schema']['schema']['required']}
        answer.update(verdict='positive',conflict='yes')
        response=dict(model=r.MODEL,choices=[dict(finish_reason='stop',message=dict(content=json.dumps(answer)))])
        self.assertEqual(r.parse(response,b)[1],'unknown')
        with self.assertRaises(ValueError):
            r.variant(original,'linked_semantics',dict(g,status='conflict'))
