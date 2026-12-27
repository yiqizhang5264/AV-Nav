"""Short prompts are opt-in. Their runtime must not weaken the existing gates."""
import copy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import ch4_assoc_policy as policy
import ch4_assoc_review as semantic
import ch4_sector_review as sector
import ch4_prompt_v2 as v2
import test_ch4_active_single as fixture


def original(k):
    fields = [dict(type='text',text='Inspect the object for category chair in exactly %d views. '
                   'Check the same physical instance. Describe visible evidence.'%k)]
    for i in range(k):
        fields += [dict(type='text',text='meta'+str(i)),dict(type='image_url',image_url=dict(url='data'+str(i)))]
    msg = dict(model=semantic.MODEL,messages=[dict(role='user',content=fields)],temperature=0,seed=0,
               chat_template_kwargs={'enable_thinking':False},max_tokens=1024,
               response_format=dict(type='json_schema',json_schema=dict(name='review_'+str(k),schema=sector.schema(k))))
    if k==1:
        return semantic.single_request(msg,'chair')
    edge = dict(matched_voxels=40,agreement=.8)
    return semantic.variant(msg,'linked_semantics',
                            dict(status='linked',edges={'A__B':'pass'},details={'A__B':edge,'B__A':edge}))


class PromptV2(unittest.TestCase):
    def test_only_text_and_limit_change(self):
        for k in [1,2,3]:
            prev=original(k)
            before=copy.deepcopy(prev)
            self.assertIs(policy.Controller.prepare_review(None,prev,'chair',k),prev)
            new=v2.Controller.prepare_review(prev,'chair',k)
            self.assertEqual(prev,before)
            self.assertEqual(new['max_tokens'],192)
            text=new['messages'][0]['content'][0]['text']
            self.assertIn('Target category: chair',text)
            self.assertNotIn('{target_category}',text)
            self.assertIn('view_'+str(k),text)
            if k>1:
                self.assertIn('Cross-view conflict.',text)
                self.assertTrue(text.endswith('[{"views": [1, 2], "matched_cells_min": 40, "agreement_min": 0.8}]'))
            if k==3:
                self.assertNotIn('the two views',text)
            new['max_tokens']=1024
            new['messages'][0]['content'][0]=prev['messages'][0]['content'][0]
            self.assertEqual(new,prev)

    def test_wrong_target_wrong_count_and_absent_links_fail_closed(self):
        with self.assertRaises(ValueError):
            v2.prepare(original(1),'bed',1)
        with self.assertRaises(ValueError):
            v2.prepare(original(1),'chair',2)
        b=original(2)
        b['messages'][0]['content'][0]['text']='Inspect for category chair in images.'
        with self.assertRaises(ValueError):
            v2.prepare(b,'chair',2)

    def test_existing_single_gate(self):
        b=v2.prepare(original(1),'chair',1)
        for value,basis,conflict,expected in [
            ('positive','target_parts','no','positive'), ('positive','other_parts','no','unknown'),
            ('positive','target_parts','yes','unknown'), ('negative','other_parts','no','negative'),
            ('negative','target_parts','no','unknown'), ('unknown','uncertain','no','unknown')]:
            self.assertEqual(policy.verdict(fixture.reply(value,basis,conflict),b)[1],expected)
        msg=fixture.reply()
        msg['choices'][0]['finish_reason']='length'
        with self.assertRaises(ValueError):
            policy.verdict(msg,b)

    def test_online_path_reaches_injected_sender(self):
        helper=fixture.SingleTest()
        self.addCleanup(helper.doCleanups)
        helper.setUp()
        c=helper.c
        c.prepare_review=v2.Controller.prepare_review
        self.assertEqual(c.verify(),'dock_requested')
        b=json.loads(c.sender.call_args[0][0])
        self.assertEqual(b['max_tokens'],192)
        self.assertIn('other_parts and negative',b['messages'][0]['content'][0]['text'])
        self.assertTrue(c.authorized)

    def test_invalid_geometry_stays_blocked(self):
        helper=fixture.SingleTest()
        self.addCleanup(helper.doCleanups)
        helper.setUp()
        helper.c.prepare_review=v2.Controller.prepare_review
        helper.test_missing_current_mask()
