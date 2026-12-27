import unittest,sys,json,base64
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import test_ch4_active_single as single
from test_ch4_prompt_v2 import original
import ch4_name_live as live
import ch4_assoc_review as semantic

class Naming(unittest.TestCase):
    def test_online_through_spatial_gate(self):
        for cat,expected in [('armchair',True),('sofa',False),('unrecognized',False)]:
            helper=single.SingleTest()
            self.addCleanup(helper.doCleanups)
            helper.setUp()
            c=helper.c
            c.prepare_review=live.Controller.prepare_review
            c.parse_review=live.Controller.parse_review.__get__(c)
            a=dict(category=cat,alternative='none',features='visible',limitations='none',conflict='no',evidence='sufficient')
            c.sender.return_value=dict(model=semantic.MODEL,choices=[dict(finish_reason='stop',
                                      message=dict(content=json.dumps(a)))])
            c.verify()
            self.assertEqual(c.dock.called,expected)
            packet=json.loads(c.sender.call_args[0][0])
            self.assertTrue(packet['messages'][0]['content'][0]['text'].endswith('Navigation goal category: chair'))
            self.assertEqual(packet['max_tokens'],192)
            self.assertFalse(packet['chat_template_kwargs']['enable_thinking'])
            self.assertNotIn('verdict',packet['response_format']['json_schema']['schema']['required'])

    def test_cross_view(self):
        for n in [2,3]:
            b=original(n)
            items=b['messages'][0]['content']
            for i in range(n):
                items[2*i+1]['text']=json.dumps(dict(view=i+1,bbox=[1,2,3,4],pose=[0,0,0,0]))
                items[2*i+2]['image_url']['url']='data:image/png;base64,AA=='
            if n==3:
                pairs=items[0]['text'].rsplit('not the category. ',1)
                items[0]['text']=pairs[0]+'not the category. '+json.dumps(json.loads(pairs[1])+[dict(views=[1,3],agreement_min=.6,matched_cells_min=88)])
            p=live.prepare(b,'chair',n)['messages'][0]['content']
            self.assertEqual(items[1:],p[1:])
            self.assertIn('40 matched',p[0]['text'])
            if n==3:self.assertIn('88 matched',p[0]['text'])
