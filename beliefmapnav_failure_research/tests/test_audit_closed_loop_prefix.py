import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from audit_closed_loop_prefix import audit


def arm(root, name, *, changed=False, branch=True):
    folder = root/name
    folder.mkdir()
    rows = [dict(phase="header",uid="scene:1",schema=1)]
    obs = [dict(uid="scene:1",schema=1)]
    for t in range(3):
        groups = {"input/observations":"obs", "voxels/active":"alternate" if t == 1 and changed else "voxels"}
        rows.append(dict(phase="begin",t=t,groups=groups))
        stopping = t == 2 and branch
        phase = "branch" if stopping else "finish"
        rows.append(dict(phase=phase,t=t,groups={"result":"result"}))
        events = [dict(kind="lookup",goal=[1,2]),dict(kind="pointnav",goal=[3,2])]
        camera = dict(camera=0,camera_xyz=[1,2,3],gps_body_height=1.5,floor=0)
        if t < 2:
            camera["rgb_sha256"] = "rgb"
        obs.append(dict(t=t,xy=[1,2],events=events,views=[camera],
                        action=3 if changed and t==2 else 1,mode="explore",goal_after=None))
    rows.append(dict(phase="footer",completed=2 if branch else 3,branch_t=2 if branch else None,
                     open_step=None,gaps=[]))
    for output, values in (("prefix.jsonl",rows),("observer.jsonl",obs)):
        (folder/output).write_text("\n".join(json.dumps(r) for r in values)+"\n",encoding="utf-8")
    return folder


class DiscrepancyTests(unittest.TestCase):
    def test_disagreement_start_and_branch_exclusion(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            result = audit(arm(root,"a"),arm(root,"b",changed=True))
            self.assertEqual(result["frozen_criterion"]["status"],"prefix_diverged")
            self.assertEqual(result["first_differences_in_time_order"],["ledger.begin/voxels/active"])
            vox = result["by_group"]["ledger.begin/voxels/active"]
            self.assertEqual((vox["first"]["t"],vox["last"]["t"],vox["different"]),(1,1,1))
            self.assertEqual(result["by_group"]["observer.issued_action"]["equal"],2)
            self.assertEqual(result["by_group"]["observer.rgb_sha256"]["unobserved_both"],1)
            self.assertEqual(result["paired_phases"],dict(begin=3,finish=2,branch=1))

    def test_matching_and_asymmetric_branches(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            a,b = arm(root,"a"),arm(root,"b")
            match = audit(a,b)
            self.assertEqual(match["first_differences_in_time_order"],[])
            self.assertEqual(match["frozen_criterion"]["status"],"matched_branch_prefix")
            asymmetric = audit(a,arm(root,"c",branch=False))
            self.assertEqual(asymmetric["frozen_criterion"]["status"],"prefix_diverged")
            self.assertEqual(asymmetric["paired_phases"],dict(begin=3,finish=2))
