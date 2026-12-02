import unittest, numpy as np
from experiment import run, a
class TestSchedule(unittest.TestCase):
 def setUp(self):
  xy=np.random.default_rng(128).integers(0,100,(20,2));self.dist=np.rint(np.linalg.norm(xy[:,None,:]-xy,axis=2)).astype(np.int32)
 def test_own_schedule_and_reference(self):
  audit=[];args=(self.dist,817,'adaptive_class',15)
  live=run(*args,audit=audit);source=a.run_population_extended(*args)
  stitch=''.join(str(row[0]) for row in audit);self.assertEqual(len(stitch),15)
  replay=run(*args,audit=[],control=stitch)
  for k in ('best_tour','trace','active_iterations','delta_trials','initial_best'):
   self.assertEqual(source[k],live[k]);self.assertEqual(live[k],replay[k])
 def test_surrogate_and_forced_modes(self):
  for mode in ('0'*15,'1'*15,'length'):
   audit=[];r=run(self.dist,224,'adaptive_class',15,audit=audit,control=mode)
   action=''.join(str(v[0]) for v in audit);self.assertEqual(action,''.join(str(v[3]) for v in audit) if mode=='length' else mode)
   self.assertEqual(r['active_iterations'],action.count('1'))
if __name__=='__main__':unittest.main()
