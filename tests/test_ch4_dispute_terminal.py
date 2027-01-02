import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_dispute_terminal as subject


class TerminalOnly(unittest.TestCase):
    def test_second_image_only(self):
        v=([1.,2.,3.,4.],[1,2,3,4],b'one')
        w=([5.,6.,7.,8.],[5,6,7,8],b'two')
        meta=dict(images=[subject.digest(x[2]) for x in (v,w)])
        output,images=subject.last(meta,[v,w])
        self.assertEqual(images,[w])
        self.assertEqual(output['images'],[subject.digest(b'two')])
        parts=subject.paired.packet(images)['messages'][0]['content']
        self.assertEqual(len(parts),3)
        self.assertEqual(json.loads(parts[1]['text']),dict(view=1,pose=w[0],bbox=w[1]))
        self.assertEqual(parts[0]['text'],subject.paired.judge.PROMPT)
        with self.assertRaises(ValueError):
            subject.last(meta,[w,v])
