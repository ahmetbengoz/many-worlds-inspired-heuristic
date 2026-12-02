# Feedback and crowding schedules
These experiments use the v6.0.0 solver and original input files without modifying that release. The v6 Zenodo DOI describes the baseline, not this extension.

Install the repository's requirements-v6.txt. From the repository root, run:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python analysis/schedule/experiment.py 6
python analysis/schedule/analyse.py
```
For reanalysis without performing search, place observations.jsonl.gz from Online Resource 1 in this folder, or restore it using the binary parts in archive (if present): `cat analysis/schedule/archive/part* > analysis/schedule/observations.jsonl.gz`. Then run only analyse.py. Fresh and official tables have 56 rows each; official substitutes the six corrected GEO matrices for their native counterparts. All baseline inputs and full baseline records are in the v6 release.

Each JSONL object is a single run: phase, instance, integer seed, method, reference length, best permutation (zero-based), verified length, initial length, delta trials, final structure, a SHA-256 digest of diagnostic snapshots and five 250-bit decision masks. In order these encode actual action, class trigger, slot trigger, objective-length trigger and whether the two numerical bounds certify the decision. A 1 means crowding/true. Transfer donor: preceding seed cyclically within each instance/panel. Snapshot t=250 is the terminal state, not an additional decision. Pilot class records repeat archived trajectories and must not be added as independent runs.

The two-sided sign test uses exact integer length differences averaged by instance, ties omitted. The fresh two-comparison family is Holm corrected. Median intervals resample paired instance blocks, not individual decisions. The official GEO recomputation is a sensitivity analysis on the same geographic inputs, not six new instances. Runtime is not compared in the instrumented study.

Combined observations.jsonl.gz SHA-256: ff054bb196f5f4300c3696273ef8131bc3ec5de222a4f0ac7864705268318cd3.
