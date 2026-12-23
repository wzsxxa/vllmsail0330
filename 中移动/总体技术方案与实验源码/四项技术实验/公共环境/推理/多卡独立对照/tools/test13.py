"""Positive and adversarial checks on copies in memory. Never changes evidence files."""
import copy,unittest
from unittest.mock import patch
import paired13 as p
from check13 import interval
class Evidence(unittest.TestCase):
    def setUp(self):
        for f in (p.paired,p.server,p.run):f.cache_clear()
    def tearDown(self):self.setUp()
    def test_work(self):
        x=p.total(['direct8'])
        self.assertEqual((x['requests'],x['tokens'],x['count']),(1280,237120,65))
        self.assertAlmostEqual(x['a']/x['b'],x['opt']/x['ref'])
        y=p.total(['connected'])
        self.assertEqual((x['tokens'],x['requests']),(y['tokens'],y['requests']))
        self.assertAlmostEqual(y['gain'],y['ref']/y['opt']-1)
        self.assertAlmostEqual(x['gain'],x['ref']/x['opt']-1)
        self.assertEqual(p.topology()['separated']['groups'],[list(range(4,8)),list(range(8,12))])
        self.assertEqual(p.total(['direct8'],p.BASE)['tokens'],11840)
        r=interval(('direct8',),200,20)
        self.assertLess(r['lo'],x['gain']);self.assertLess(x['gain'],r['high'])
    def test_length_matrix(self):
        from sweep13 import registered
        v=registered()['plan']
        self.assertEqual(len(v['order']),72)
        for k in range(-1,5):
            self.assertEqual(sorted((s,n)for s,n,r in v['order']if r==k),[(s,n)for s in (256,384,512,768)for n in (64,128,256)])
        self.assertEqual(sum(t=='tp8'for a,b,t in v['selected']),6)
    def test_changed_deployment_rule(self):
        import sweep13
        read=p.j
        def changed(f):
            v=read(f)
            if f==sweep13.DEST:v['plan']['selected'][0][2]='two_tp4'
            return v
        with patch.object(sweep13,'j',changed),self.assertRaises(AssertionError):sweep13.registered()
    def test_assignment(self):
        from site13 import choose
        self.assertEqual([k for k in p.CHECK if choose(k)=='two_tp4'],[(32,512,128),(32,1024,64)])
        self.assertEqual(choose((1,2048,64)),'tp8')
    def test_overlap(self):
        with self.assertRaises(AssertionError):p.total(['direct8','direct8'])
    def mutate(self,change,target='grid'):
        read=p.read
        def changed(tag,k):
            items=read(tag,k)
            if tag!='ms8d' or k!=target:return items
            items=copy.deepcopy(items);change(items);return items
        with patch.object(p,'read',changed),self.assertRaises(AssertionError):
            if target=='grid':p.paired('direct8')
            else:p.simple_score('ms8a','ms8d',target)
    def test_missing_rep(self): self.mutate(lambda x:x.pop())
    def test_repeated_prompt(self):self.mutate(lambda x:x[1]['rows'][0].update(q=x[0]['rows'][0]['q']))
    def test_input(self):self.mutate(lambda x:x[-1]['rows'][0].update(q='6'*64))
    def test_first_time(self):self.mutate(lambda x:x[1]['rows'][0].update(first=0))
    def test_count(self):self.mutate(lambda x:x[1].update(tokens=0))
    def test_hits(self):self.mutate(lambda x:x[1]['delta'][0].update(prefix_cache_hits_total=1))
    def test_preemption(self):self.mutate(lambda x:x[1]['delta'][0].update(num_preemptions_total=1))
    def test_empty_elapsed(self):self.mutate(lambda x:x[1].update(sec=0))
    def test_wrong_slot(self):self.mutate(lambda x:x[1].update(ts=x[0]['ts']))
    def test_incomplete_counter(self):self.mutate(lambda x:x[1]['delta'][0].update(generation_tokens_total=128.01))
    def test_load_order(self):self.mutate(lambda x:x.__setitem__(slice(0,12),x[6:12]+x[:6]))
    def test_pooled_counts(self):
        read=p.read
        def changed(tag,k):
            batch=read(tag,k)
            if tag!='ms44a' or k!='grid':return batch
            batch=copy.deepcopy(batch)
            batch[1]['delta'][0]['generation_tokens_total']-=1
            batch[1]['delta'][1]['generation_tokens_total']+=1
            return batch
        with patch.object(p,'read',changed),self.assertRaises(AssertionError):p.paired('A')
    def test_sampling(self):self.mutate(lambda x:x[1]['delta'][0].update(spec_decode_num_drafts_total=1))
    def test_bad_score(self):self.mutate(lambda x:x[55].update(hit=not x[55]['hit']),'ceval')
    def test_changed_question(self):self.mutate(lambda x:x[8].update(q='4'*64),'gsm')
    def test_config(self):
        read=p.j
        def changed(path):
            v=read(path)
            if path==p.D/'ms8d'/'runner.json':v['cmd']+=['--speculative-config','{}']
            return v
        with patch.object(p,'j',changed),self.assertRaises(AssertionError):p.paired('direct8')
    def test_length_assignments(self):
        import holdout13 as h
        data=h.registered()['plan']
        self.assertEqual(len(data['assignments']),12)
        self.assertEqual(sum(v[3]=='new' for v in data['assignments']),8)
        self.assertEqual(h.select(32,384,192),'two_tp4')
        self.assertEqual(h.select(32,384,256),'tp8')
        self.assertEqual(h.choose((32,384,192)),'tp8')
        with self.assertRaises(AssertionError):h.select(8,384,192)
    def test_check_stationary(self):
        import holdout13 as h
        if not (h.D/'vx44'/'validation.jsonl').exists():self.skipTest('holdout not finished')
        a=h.audit()
        all=a['stationary']['all']
        self.assertEqual((all['tokens'],all['requests'],all['batches']),(312320,1920,60))
        for kind,tag in [('original','vx8'),('tp8','vx8k'),('two_tp4','vx44')]:
            timed=[v for v in p.read(tag,'validation')if v['rep']>=0]
            self.assertAlmostEqual(sum(z['sec']for z in timed),all[kind]['sec'])
            self.assertAlmostEqual(sum(z['tokens']for z in timed)/sum(z['sec']for z in timed),all[kind]['tps'])
            self.assertAlmostEqual(a['stationary']['new'][kind]['sec']+a['stationary']['recheck'][kind]['sec'],all[kind]['sec'])
    def test_reject_changed_plan(self):
        import holdout13 as h
        record=p.j(h.DEST)
        record['plan']['assignments'][2][2]='other'
        with patch.object(h,'j',lambda path:record),self.assertRaises(AssertionError):h.registered()
    def test_reject_copied_input(self):
        import holdout13 as h
        if not (h.D/'vx44'/'validation.jsonl').exists():self.skipTest('holdout not finished')
        def changed(tag,k):
            result=p.read(tag,k)
            if (tag,k)!=('vx44','validation'):return result
            v=copy.deepcopy(result)
            v[1]['rows'][0]['q']=p.read('ms8c','boundary')[0]['rows'][0]['q']
            return v
        with patch.object(h,'read',changed),self.assertRaises(AssertionError):h.audit()
    def test_replicas(self):
        with self.assertRaises(AssertionError):p.summary(['mp44a','mp44a'])
if __name__=='__main__':
    if not __debug__:raise SystemExit('Please enable assertions.')
    unittest.main()
