"""CPU-only interface checks. No final method manifest, dataset or simulator is created."""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SCRIPTS=Path(__file__).resolve().parents[1]/'research/chapter4'
sys.path.insert(0,str(SCRIPTS))
import frozen_candidate


class FinalCandidateContractTest(unittest.TestCase):
    def test_missing_release_artifact(self):
        with TemporaryDirectory() as d:
            with self.assertRaises(FileNotFoundError):
                frozen_candidate.verify(Path(d)/'absent.json','0'*64)

    def test_readonly_external_install_and_actual_arm_dispatch(self):
        try:
            import recoverable_native,diagnostic_output
        except ModuleNotFoundError as e:
            if e.name=='fcntl':self.skipTest('Linux execution worker')
            raise
        with TemporaryDirectory() as d:
            root=Path(d);entry=root/'fixture.py';config=root/'config.json'
            entry.write_text("def install(*, config, models, output_dir):\n"
                "    assert config['nested'] == (5, 9)\n"
                "    try: config['new'] = 1\n"
                "    except TypeError: pass\n"
                "    else: raise AssertionError('config must be read-only')\n"
                "    assert dict(models) == {}\n"
                "    (output_dir/'installed').write_text('CPU test only')\n")
            config.write_text('{"nested":[5,9]}')
            a=dict(worktree=d,entrypoint=dict(relative_path=entry.name,sha256=frozen_candidate.sha(entry)),
                   config=dict(relative_path=config.name,sha256=frozen_candidate.sha(config)),models={},
                   method_id='unit-test-only',git_commit='fixture',native_environment_sha256='fixture',shared_services_sha256='fixture')
            state=[]
            def module(name, *args, **kwargs):
                self.assertEqual(name,'vlfm.run')
                self.assertTrue((root/'installed').is_file())
            runner=SimpleNamespace(runpy=SimpleNamespace(run_module=module))
            def worker(dst,arm,cap):
                state.append((arm,cap))
                runner.runpy.run_module('vlfm.run')
            runner.worker=worker
            old_path=sys.path[:]
            try:
                with patch.object(recoverable_native,'load_native',return_value=runner),patch.object(frozen_candidate,'verify',return_value=a),\
                        patch.object(diagnostic_output,'install',return_value=lambda:0),patch.object(recoverable_native.atexit,'register',side_effect=lambda f:f):
                    recoverable_native.child(root/'unused',root,'frozen_candidate',500,'compact',['engineering_fixture','no-method-release'])
            finally:sys.path[:]=old_path
            self.assertEqual(state,[('baseline',500)])
            self.assertEqual(json.loads((root/'candidate_runtime.json').read_text())['method_id'],'unit-test-only')
            self.assertFalse((root/'method_release.json').exists())


if __name__=='__main__':
    unittest.main()
