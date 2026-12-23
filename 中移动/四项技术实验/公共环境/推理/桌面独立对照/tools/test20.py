"""Positive and fault-injection checks. Never edit the archived traces."""
import unittest,copy,math,sys
from pathlib import Path
sys.dont_write_bytecode=True
import audit20 as a
class AuditTests(unittest.TestCase):
    def corrupt(self,key,value):
        tag='fieldB_ui'
        data=copy.deepcopy(list(a.records(tag).values()))
        data[0][key]=value
        with self.assertRaises(AssertionError):a.inspect(tag,data)
    def test_wrong_file(self):self.corrupt('inhash','0'*64)
    def test_wrong_output(self):self.corrupt('outhash','1'*64)
    def test_wrong_grade(self):self.corrupt('score',-1)
    def test_wrong_file_grade(self):self.corrupt('file_score',42)
    def test_wrong_judging_time(self):self.corrupt('judge_sec',.0000123)
    def test_missing_round(self):self.corrupt('rounds',0)
    def test_changed_token_sum(self):self.corrupt('htoks',-1)
    def test_changed_model_time(self):self.corrupt('model_s',123.4)
    def test_invalid_clock(self):self.corrupt('init_s',math.nan)
    def test_incomplete(self):
        p=list(a.records('fieldB_ui').values())
        with self.assertRaises(AssertionError):a.inspect('fieldB_ui',p[1:])
    def test_duplicate(self):
        p=list(a.records('fieldB_ui').values())
        with self.assertRaises(AssertionError):a.inspect('fieldB_ui',[p[1]]+p[1:])
    def test_early_restore(self):
        x=copy.deepcopy(next(iter(a.records('renewA_focus').values())))
        x['steps'][0]['restored']=True
        with self.assertRaises(AssertionError):a.verify_steps(x,True)
    def test_limit(self):
        x=copy.deepcopy(next(iter(a.records('renewA_focus').values())))
        x['steps'][0]['permitted']=12
        with self.assertRaises(AssertionError):a.verify_steps(x,True)
    def test_images(self):
        v=a.frames()
        self.assertTrue(all(t['n']==182 and t['unique_frames']==88 for q in v.values()for t in q.values()))
    def test_pairs(self):
        self.assertEqual([len(a.pairs(k))for k in a.VIEWS],[182]*len(a.VIEWS))
        self.assertEqual(a.summary(a.pairs('scope'))['both'],64)
    def test_plans(self):
        for k in a.PANELS:
            for r in 'AB':
                a.runcheck(k+r)
                a.guardcheck(k+r)
    def test_equal_times(self):
        x=a.pairs('field')
        q=a.summary([(u,u)for u,v in x])
        self.assertTrue(abs(q['inclusive']['paired_gain'])<1e-12)
        self.assertEqual(q['both'],q['before'])
    def test_full(self):
        q=a.summary20()
        self.assertEqual(q['total'],3458)
        self.assertEqual(len(q['panels']),12)
        self.assertEqual(len({v['port']for v in q['panels'].values()}),12)
if __name__=='__main__':unittest.main(verbosity=2)
