# Crossed action schedules in routing and scheduling
The solver records binary actions from 16 live searches on one instance, replays all 16 tapes for each recipient, and records three fixed policies. Each 320-row block contains 16 live runs, 16 identical self-replays, 240 foreign replays, and 48 fixed-policy runs. Self-replays are validation records, not independent samples. Lower objective is better.

## Reproduction
Use Python 3.12 with numpy, scipy, pandas and matplotlib and a C++17 compiler (tested with GCC 14.2, little-endian Linux). From this directory:
1. `python run.py 6`: generate data, compile, execute the two 86-instance banks (raw and raw_independent).
2. `python analyse.py`: independently check best permutations, scheduling optima, exposure, and self-replay; write instance and shift tables.
3. `python external.py 6`: run all 375 OR-Library instances and validate every saved schedule.
4. `python near.py`: rerun the 32 TSPLIB cases with candidate lists and validate.
5. `python population_audit.py`: verify structural-control records on 56 cases, including the official geographical distances.
6. `python profile.py` and `python figures.py`: produce target-hit intervals and three figures.
If only the Git source is used, first run `python restore_inputs.py` from the directory in the full repository. The anonymous supplement already includes all inputs. Raw output is reproducible and is also distributed with the supplementary material. The OR-Library data and source/license notes are in orlib/. The TSPLIB input hashes appear in tsp.csv for all 32 public cases. Population records include 24 generated cases. The new execution is independent of the population solver.
The large run CSVs store donor -1 = live; 0–15 = replay; 16 = no strong moves; 17 = always strong; 18 = strong on every eighth iteration. actions and trigger must be read as strings (retain leading zeros). b40 and b80 are best costs after 40 and 80 iterations, final is best after 160. sequence uses zero-based item IDs. opt stores the supplied reference, which is not an optimality certificate for all OR-Library cases. raw*/ directories follow a common schema; .cert contains reference and (only for generated scheduling) an optimal permutation. The scheduling difference is scaled by 100/(total processing time × total weight); it is not a percentage of the optimum. The experiment is deterministic from recorded streams. Protocol file describes which checks followed inspection. No runtime comparison is intended.

## Post hoc endpoint and replay-budget audit
Run `python paired_audit.py` after generating the external panel and the shift table.
For each external instance, joint_instances.csv gives exact signed numerators over 240
for the mean cost reduction and target-hit gain from using live feedback. Positive values
always favor live control. joint_summary.csv cross-tabulates the two signs at each size.
rotation_budget.csv gives conditional assignment error (percentage points of routing
optimum) for a uniform sample of k distinct cyclic shifts from the 15 available, not
uncertainty due to instance or seed selection. The two follow-ups are descriptive.
