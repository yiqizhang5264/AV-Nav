"""Contract tests use generated records, never evidence for a baseline outcome."""

import gzip
import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path


MODULE = Path(__file__).resolve().parents[1] / 'scripts/build_episode_index.py'
spec = importlib.util.spec_from_file_location('build_episode_index', MODULE)
index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(index)


def write_gzip(path, episodes):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        json.dump({'episodes': episodes}, f)


def dataset_episode(scene, yaw):
    return dict(scene_id='hm3d/00000-'+scene+'/'+scene+'.basis.glb', episode_id='0',
                start_position=[0,0,0], start_rotation=[0,math.sin(yaw/2),0,math.cos(yaw/2)],
                object_category='sofa',info={'geodesic_distance':7})


def row(i, yaw, failure=None):
    return dict(global_index=i,metrics={'start_yaw':yaw},failure_id=failure, episode_uid='',
                failure_reason=failure[-1] if failure else 'did_not_fail',stdout_path='log',stdout_end_line=20)


class IndexTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_raw_ids_repeat_and_scene_order_can_be_nonlexical(self):
        dataset = self.root/'val.json.gz'
        write_gzip(dataset, [])
        write_gzip(self.root/'content/a.json.gz', [dataset_episode('a', 3.12)])
        write_gzip(self.root/'content/z.json.gz', [dataset_episode('z', -.4),dataset_episode('z', .1)])
        scenes, hashes = index.dataset_rows(dataset)
        rows = [row(0,-.4,('z','0','false_negative')), row(1,.1), row(2,3.12-2*math.pi)]
        errors, offsets = index.identify(rows,scenes)
        self.assertEqual([], errors)
        self.assertEqual({'a':[2],'z':[0]}, offsets)
        self.assertEqual(['z:0','z:1','a:0'], [r['episode_uid'] for r in rows])
        self.assertEqual(['0','0','0'], [r['raw_episode_id'] for r in rows])
        self.assertEqual(3, len(hashes))

    def test_all_success_tied_headings_and_no_identity_anchor(self):
        ep = lambda name: dict(scene_id=name, episode_id='0', expected_yaw=.5)
        rows = [row(0,.5),row(1,.5)]
        errors, _ = index.identify(rows, {'a':[ep('a')], 'b':[ep('b')]})
        self.assertTrue(errors)
        self.assertEqual(['',''], [r['episode_uid'] for r in rows])

    def test_heading_disagrees_with_named_failure(self):
        rows = [row(0,-1,('z','0','false_negative'))]
        errors, _ = index.identify(rows, {'z':[dict(scene_id='z',episode_id='0',expected_yaw=1)]})
        self.assertTrue(errors)
        self.assertEqual('', rows[0]['episode_uid'])

    def test_interrupted_attempt_does_not_convert_last_image_dir_into_record(self):
        d = self.root/'suite/shards/0400_0500/attempt_001'
        for ordinal in (1,2,3):
            (d/'merge_images'/str(ordinal)).mkdir(parents=True)
        fail, success = {'success':0.,'start_yaw':1.}, {'success':1.,'start_yaw':2.}
        log = ["start_split:  400", "end_split:  500", "last_episodes:  0",
               "Step: 0 | Mode: initialize | Action: 2", f"episode_stats:  {fail}",
               "Success rate: 0.00% (0 out of 1)", "Episode 41 in scene z failed due to 'false_positive'.",
               "Step: 0 | Mode: initialize | Action: 2", f"episode_stats:  {success}",
               "Success rate: 50.00% (1 out of 2)", "Step: 0 | Mode: initialize | Action: 2"]
        (d/'stdout.log').write_text('\n'.join(log))
        final = [log[5], 'failure reason: false_positive', f'episode stats: {fail}',
                 log[9], 'failure reason: did_not_fail', f'episode stats: {success}']
        (d/'final_result.txt').write_text('\n'.join(final))
        (d/'provenance.txt').write_text('start_split=400\nend_split=500\n')
        audit = dict(attempts=[],issues=[])
        rows = index.load_attempt(d, 'main', audit)
        self.assertEqual([400,401], [r['global_index'] for r in rows])
        self.assertEqual(['1','2'], [Path(r['image_dir']).name for r in rows])
        self.assertEqual([1,8], [r['stdout_start_line'] for r in rows])
        self.assertEqual([7,10], [r['stdout_end_line'] for r in rows])
        self.assertEqual(['3'], audit['attempts'][0]['unmatched_image_dirs'])
        self.assertEqual(1, audit['attempts'][0]['trailing_uncompleted_action_prints'])
        self.assertEqual([], audit['issues'])
        (d/'final_result.txt').write_text('\n'.join(final+["Success rate: 33.33% (1 out of 3)"]))
        with self.assertRaisesRegex(ValueError,'incomplete final triplet'):
            index.load_attempt(d, 'main', audit)

    def test_missing_final_with_completed_stdout_is_reported(self):
        d = self.root/'suite/shards/0000_0001/attempt_001'
        d.mkdir(parents=True)
        (d/'stdout.log').write_text("episode_stats:  {'success': 1.0}\n")
        with self.assertRaisesRegex(ValueError, 'count mismatch'):
            index.load_attempt(d, 'main', dict(issues=[],attempts=[]))

    def test_manifest_swapped_image_dirs_and_extra_mp4_are_reported(self):
        image_dir = self.root/'run/merge_images/10'
        image_dir.mkdir(parents=True)
        (image_dir/'0.jpg').write_bytes(b'nonempty synthetic inventory fixture')
        media = self.root/'media'
        media.mkdir()
        (media/'x.mp4').write_bytes(b'synthetic fixture')
        (media/'extra.mp4').touch()
        manifest = media/'manifest.jsonl'
        record = dict(scene='z',episode_id='3',frame_count=1,source=str(image_dir.parent/'11'),
                      video='x.mp4',failure_reason='false_positive')
        manifest.write_text(json.dumps(record)+'\n')
        rows = [dict(image_dir=str(image_dir), scene_id='z', episode_id='3',success=0,
                     action_print_count=1,policy_steps_contiguous=True,identity_basis='stdout_failure+dataset_order+start_yaw',
                     failure_reason='false_positive')]
        audit = {'issues':[]}
        index.check_media(rows,manifest,audit,False)
        self.assertEqual(2, len(audit['issues']))
        self.assertEqual([str(media/'extra.mp4')], audit['video_inventory']['extra_paths'])
        self.assertNotIn('video_path', rows[0])
        (image_dir/'0.jpg').write_bytes(b'')
        index.check_media(rows,manifest,audit,False)
        self.assertEqual(1,rows[0]['zero_byte_jpg_count'])
        self.assertEqual('unresolved',rows[0]['image_mapping_basis'])


if __name__ == '__main__':
    unittest.main()
