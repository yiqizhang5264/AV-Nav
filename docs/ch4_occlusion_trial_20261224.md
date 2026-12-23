# HM3Dv1 occlusion diagnostic, DYehNKdT76V:47

One development case previously inspected for failure analysis. Do not count these reset trials in a benchmark, tune thresholds on the case, or report an aggregate SR gain. Both runs used scripts/ch4_occlusion_trial.py with --spec /home/zyq/AV-Nav/runs/ch4_canonical_2000_20261212/specs/0562.json and independent output folders under /home/zyq/AV-Nav/runs. Both used the existing BeliefMapNav stack, seed 100, 500 actions maximum, no forced action or semantic annotation input. The reference is the earlier chapter 4 run.

| Version | GPU | Actions | Success | SPL | End distance in m | Output relative to runs |
|---|---:|---:|---:|---:|---:|---|
| 79ac5dc, existing trigger | 3 | 386 | 0 | 0 | 4.51673 | ch4_reconcile92_side005_20261220a/episodes/0562/attempt_01/run |
| e2e955a, interior occlusion | 0 | 55 | 1 | 0.777308 | 0.06053 | ch4_occlusion_from_reset_20261223_a |
| 44c2426, also allow up to two transit repairs | 3 | 176 | 1 | 0.232492 | 0.05002 | ch4_occlusion_from_reset_20261224_b |

Both trials detected a near surface to the left of the weak mask at t10, retained it during the initial scan and changed the first action at t12. No designated joint review was issued. Native verification and stop completed each run. A second proposal in the faster trial followed a sink at t34, with zero toilet pixels in its box. The subsequent t42 observation correctly identified the toilet. The second variant re-associated the initial target at t132, reached a better position at t157, rejected all five formal stations and handed control back to exploration. A native turn led to confirmation at t158 and native STOP at t175. The target was outside the visible semantic mask at that last step. Scoring success does not imply terminal visual confirmation.

The paired_check.json and exit.json files record identity, metrics and termination. Semantic audit 9f5d404 was only run after termination. All RGB and normalized depth hashes matched for 55/55 and 176/176 steps respectively. See post/audit.json, run/active/events.jsonl, run/single_env.json, run/worker.log and trial.json under the two trial folders. Spec SHA-256 1a419ab9011e6c78a272095760630b7ad5f14bc1cf90b8f8c8c0130fa1af9303. The second variant was developed after observing the first transit interruption and is exploratory. Before broader assessment, check projection ambiguity, duplicate size requests before budget gating, and the mismatch between rejected predicted visibility and the usable native view.
