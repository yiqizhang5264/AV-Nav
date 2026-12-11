from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import unittest

from research.chapter4.lock_shared_source_actions import lock
from research.chapter4.register_fresh_source180 import pose


class SharedBlindAcquisition(unittest.TestCase):
    def test_pose_sign_and_category_do_not_hide_duplicate(self):
        a=dict(start_position=[1,2,3],start_rotation=[0.,0.,1.,0.],category="sofa")
        b=dict(a,start_rotation=[0.,0.,-1.,0.],category="chair")
        self.assertEqual(pose("scene",a),pose("scene",b))

    def inputs(self,folder):
        public=folder/"source";public.mkdir()
        def save(path,rows):
            data=b"".join((json.dumps(row)+"\n").encode() for row in rows);path.write_bytes(data)
            return hashlib.sha256(data).hexdigest()
        srcsha=save(public/"sources.jsonl",[dict(row_sha256="a",acquired=True),dict(row_sha256="b",acquired=False)])
        (public/"ready.json").write_text(json.dumps(dict(n=2,manifest_sha256="registration",sources_sha256=srcsha)))
        root=folder/"root.jsonl";roots=save(root,[dict(row_sha256="a",controls={"run":[1]}),dict(row_sha256="b",controls={})])
        relay=folder/"relay.jsonl";relays=save(relay,[dict(row_sha256="a",controls={"range":[3,1,1]}),dict(row_sha256="b",controls={})])
        return public,root,roots,relay,relays

    def test_distinct_physical_controls_and_no_cue(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);args=self.inputs(folder)
            lock(*args,folder/"locked")
            a,b=(json.loads(line) for line in (folder/"locked/choices.jsonl").read_text().splitlines())
            self.assertEqual(a["controls"]["shared/forward"],a["controls"]["root/run"])
            self.assertEqual(len(a["commands"]),3)
            self.assertEqual(b["commands"],{})

    def test_changed_input_cannot_launch(self):
        with TemporaryDirectory() as tmp:
            folder=Path(tmp);args=self.inputs(folder)
            args[3].write_text("{}")
            with self.assertRaisesRegex(ValueError,"changed signed"):
                lock(*args,folder/"locked")
            self.assertFalse((folder/"locked").exists())
