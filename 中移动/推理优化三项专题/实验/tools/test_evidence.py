"""Offline regression tests for chapter 11, 13 and 20 measurements.

Run from the archive with python -B tools/test_evidence.py.
The tests read published measurements, mutate copies in memory and create only
48-byte artificial tensor payloads in temporary directories. No device or remote
model is needed. The partitioning module imports the requests dependency.
"""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

if not __debug__:
    raise RuntimeError("请用普通 Python 模式复核，勿使用 -O")

sys.dont_write_bytecode = True
here = Path(__file__).resolve().parent
sys.path.insert(0, str(here))
import audit
sys.path.insert(0, str(here.parent / 'src'))
import checkpoint
import guard
import largeplan


class Loading(unittest.TestCase):
    def test_fault_cases(self):
        # Exercise the same reader and sharder as the real runs. Rewriting
        # the 48-byte fixture never touches a downloaded checkpoint.
        self.assertEqual(len(guard.forcase), 17)
        for case in guard.forcase:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                guard.fixture(tmp, case)
                result = 'clean'
                try:
                    tensors, _, cfg = checkpoint.scan(tmp)
                    n = 4 if case == 'nondivisible' else 2
                    layout = checkpoint.assign(tensors, n, 1, cfg['num_hidden_layers'])
                except checkpoint.CheckError as exc:
                    result = str(exc)
                want = 'gap_or_overlap' if case in ('gap', 'overlap') else case
                self.assertEqual(result, want)
                if case == 'clean':
                    self.assertEqual([r['logical'] for r in layout], [24, 24])

    def test_layout(self):
        # Vision and MTP names can also contain ".layers.". These must
        # not acquire the ownership or layer number of a text layer.
        for name, want in [
            ('model.layers.8.input_layernorm.weight', ('decoder', 8)),
            ('model.visual.layers.8.proj.weight', ('vision', None)),
            ('mtp.layers.8.norm.weight', ('mtp', None)),
        ]:
            with self.subTest(name=name):
                self.assertEqual(checkpoint.region(name), want)


class Pipeline(unittest.TestCase):
    def test_325_against_exhaustive_search(self):
        # No throughput number is inferred from the partition objective.
        self.assertEqual(largeplan.check(), 325)

    def test_unequal_segments(self):
        # The middle layer is heavy, so it must be left on its own.
        sizes = [1, 2, 3, 10, 2, 3, 4]
        points = largeplan.optimize(sizes, 3)
        self.assertEqual(points, [3, 4])
        self.assertEqual(largeplan.sumseg(sizes, points), [6, 10, 9])

    def test_limits(self):
        self.assertEqual(largeplan.optimize([5, 3, 7], 1), [])
        self.assertEqual(largeplan.optimize([5, 3, 7], 3), [1, 2])
        for k in (0, 4):
            with self.assertRaises(AssertionError):
                largeplan.optimize([5, 3, 7], k)


class PairedWork(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = audit.rows('s_ref/regular')
        cls.modified = audit.rows('s_join2/regular')

    def test_reported_reference(self):
        row = audit.timepairs('s_ref', 's_join2', 'regular')[0]
        self.assertEqual(row['load'], (1, 128, 128))
        self.assertEqual(round(100 * row['gain'], 2), 58.29)

    def test_bad_evidence_rejected(self):
        mutations = {
            '输入不同': lambda r: r['rows'][0].update(q='different'),
            '少收输出': lambda r: r['rows'][0]['ids'].pop(),
            '事件漏记': lambda r: r['rows'][0]['t'].pop(),
            '吞吐错配': lambda r: r.update(sec=2*r['sec']),
            '缓存串用': lambda r: r['delta'].update(prefix_cache_hits_total=16),
            '批次序号': lambda r: r.update(rep=10),
        }
        for name, change in mutations.items():
            with self.subTest(case=name):
                data = deepcopy(self.modified)
                change(next(r for r in data if r['rep'] == 0))
                # Keep original input series and service metadata unchanged.
                with patch.object(audit, 'rows', side_effect=[self.original, data]):
                    with self.assertRaises(AssertionError):
                        audit.timepairs('s_ref', 's_join2', 'regular')

    def test_same_card_count_different_devices(self):
        left = audit.runner('s_ref')
        right = deepcopy(left)
        right['cards'] = [left['cards'][0] + 1]
        with patch.object(audit, 'runner', side_effect=[left, right]):
            with self.assertRaises(AssertionError):
                audit.match('s_ref', 's_join2')


class TaskCompletion(unittest.TestCase):
    @staticmethod
    def trial(score, seconds):
        return dict(score=score, total_s=seconds, init_s=.3, judge_sec=.2)

    def test_failure_cannot_be_a_fast_success(self):
        item = self.trial
        # The second pair ends much earlier by abandoning the task. It
        # changes overall occupancy but must not increase paired speed.
        s = audit.summarize([
            (item(1, 8), item(1, 4)),
            (item(1, 20), item(0, .01)),
            (item(0, 3), item(1, 5)),
        ])
        self.assertEqual((s['both'], s['before_only'], s['after_only']), (1, 1, 1))
        self.assertAlmostEqual(s['execute']['paired_gain'], 1.)
        self.assertAlmostEqual(s['inclusive']['paired_gain'], 8.5 / 4.5 - 1)
        self.assertAlmostEqual(s['inclusive']['all_before'], 32.5)
        self.assertAlmostEqual(s['inclusive']['all_after'], 10.51)

    def test_mismatched_source(self):
        cases = audit.get('desktop/selection.json')['cases']
        sources = {c['id']: c for c in cases}
        first = audit.rows('visits/proofA_ref')[0]
        # Alter an input fingerprint in a temporary Python dictionary.
        sources[first['id']]['sha256'] = '0' * 64
        with self.assertRaises(AssertionError):
            audit.visit('proofA_ref', sources)

    def test_unchanged_tasks(self):
        counts = audit.manifests()
        self.assertGreaterEqual(counts['scope.sha256'], 2)
        sample = audit.desktop(['proof', 'cross'])
        self.assertEqual(sample['proof']['both'], 52)
        cross = sample['cross']
        self.assertEqual((cross['before'], cross['after'], cross['both']), (65, 59, 56))
        self.assertEqual(round(100 * cross['inclusive']['paired_gain'], 2), 131.28)


class DesktopAndTransfer(unittest.TestCase):
    def test_denominators(self):
        part = audit.desktop(['scope'])['scope']
        self.assertEqual((part['attempts'], part['before'], part['after']), (182,64,71))
        self.assertEqual((part['both'], part['before_only'], part['after_only']), (64,0,7))
        self.assertEqual(round(100*part['inclusive']['paired_gain'],2),119.42)
        self.assertEqual(round(100*part['inclusive']['all_success_rate_gain'],2),124)
        self.assertNotEqual(part['execute']['paired_gain'],part['inclusive']['paired_gain'])

    def test_edit_replay(self):
        checks=audit.fixed_commands()
        self.assertEqual([row[-2:] for row in checks],[[0,1],[0,1],[1,1],[0,1],[0,1],[0,1]])

    def test_fill_order(self):
        data=audit.fill_order()
        for l in 'AB':
            ui=data['scope'+l+'_ui']
            joint=data['scope'+l+'_joint']
            self.assertEqual((ui['written'],joint['written']),(28,1))
            self.assertEqual((ui['score'],joint['score']),(1,0))
            self.assertEqual(sorted(ui['sequence']),sorted(joint['sequence']))
            self.assertNotEqual(ui['sequence'],joint['sequence'])

    def test_early_termination(self):
        data=audit.transfer_timing()
        self.assertEqual(len(data),4)
        for trial in data.values():
            self.assertEqual(len(trial['tickets']),6)
            self.assertEqual([z['concurrency'] for z in trial['gsm']],[1,8])
        eight=data['x2s']['gsm'][1]
        self.assertEqual(eight['eos_batches'],1)
        self.assertEqual(round(100*eight['gain'],2),57.79)
        self.assertEqual(round(100*eight['without_early'],2),56.95)

    def test_final_fingerprint_error(self):
        # A replaced receipt cannot be validated simply because it has the same score.
        copies=audit.get('desktop/fill_check.json')
        copies[-1]['receipt']='0'*64
        with patch.object(audit, 'get', return_value=copies):
            with self.assertRaises(AssertionError):
                audit.fill_order()


class PressureAndFiles(unittest.TestCase):
    def test_scope_explicit_save(self):
        records=audit.scoring_views()
        primary=records['scope'];other=records['check']
        self.assertEqual(primary['file'],primary['task'])
        self.assertEqual((primary['explicit']['before'],primary['explicit']['after']),(60,71))
        self.assertEqual(round(primary['explicit']['inclusive']['paired_gain']*100,2),103.01)
        self.assertEqual(other['file']['before'],other['task']['before']+1)
        self.assertEqual(round(other['file']['inclusive']['paired_gain']*100,2),49.37)

    def test_zoom_actions_match_sheet(self):
        original=audit.get
        bad=original('desktop/zoom_check.json')
        bad[-1]['final']+=1
        with patch.object(audit,'get',side_effect=lambda name:bad if name=='desktop/zoom_check.json'else original(name)):
            with self.assertRaises(AssertionError):
                audit.scoring_views()

    def test_restart_replay(self):
        results=audit.reproducibility()
        self.assertEqual(len(results),13)
        self.assertEqual(results[0]['at_least']['384'],0)
        self.assertEqual(results[0]['median'],51)
        self.assertEqual(results[2]['at_least']['384'],6)
        self.assertTrue(all(len(t['prefix'])==16 for t in results))

    def test_changed_order_index(self):
        old=audit.rows
        bad=old('seq6orig/order235')
        bad[-2]['rows'][0]['index']=0
        with patch.object(audit,'rows',side_effect=lambda name:bad if name=='seq6orig/order235'else old(name)):
            with self.assertRaises(AssertionError):
                audit.reproducibility()

    def test_meter_counts(self):
        r=audit.measured_readings()
        self.assertEqual(r['same_readings'],dict(meter6orig=32,meter6lean=32))
        for tag in ['meter6orig','meter6lean']:
            for kind,v in r[tag]['by_request'].items():
                self.assertEqual(v['targets'],1024)
                self.assertLessEqual(v['exact'],v['ordered'])
                self.assertLessEqual(v['ordered'],v['reorder'])
                self.assertLessEqual(v['order_hits'],v['id_hits'])

    def test_wrong_meter_reference(self):
        old=audit.rows
        bad=old('meter6orig/meter')
        bad[0]['rows'][0]['gold'][0][1]+=1
        with patch.object(audit,'rows',side_effect=lambda name:bad if name=='meter6orig/meter'else old(name)):
            with self.assertRaises(AssertionError):
                audit.measured_readings()

    def test_recovery_counts(self):
        r=audit.measured_readings()['reordered']['meter6lean']
        self.assertEqual(r['items'],{'00':17,'01':147,'10':34,'11':826})
        self.assertEqual(r['requests']['01'],17)
        self.assertEqual(r['requests']['10'],1)

    def test_digit_handling(self):
        from meter235 import score
        gold=[[8032,635366],[7827,109709]]
        ok=score('8032： 635366\n7827:109709',gold)
        self.assertEqual(ok['order_hits'],2)
        self.assertEqual(ok['exact'],0)
        self.assertEqual(score('8032:0635366\n7827:01',gold)['restored_hits'],0)
        self.assertEqual(score('8032:635366\n8032:635366\n7827:109709',gold)['restored_hits'],1)
        backwards=score('7827:109709\n8032:635366',gold)
        self.assertEqual(backwards['order_hits'],0)
        self.assertEqual(backwards['restored_hits'],2)

    def test_observed_categories(self):
        r=audit.recount_formats()
        self.assertEqual(r['meter6lean']['all']['leading_zero'],237)
        self.assertEqual(r['meter6lean']['all']['wrong'],160)
        self.assertEqual(r['meter6lean']['all']['elsewhere'],93)
        self.assertEqual(sum(r['paired'].values()),96)
        for t in ['free','constrained']:
            self.assertEqual(r[t]['all']['count'],96)
            self.assertEqual(sum(r[t][k]['count'] for k in ('adjacent','spaced','shuffled')),96)

    def test_invalid_grammar_and_pairs(self):
        old=audit.rows
        for case in ['wrong_format','wrong_question','swapped_turn','edited_output']:
            with self.subTest(case=case):
                source='guard6lean/format'
                bad=old(source)
                r=bad[1]
                if case=='wrong_format':r['pattern']=r'[0-9]+'
                elif case=='wrong_question':r['rows'][0]['q']='other'
                elif case=='swapped_turn':r['turn']=0
                elif case=='edited_output':r['rows'][0]['answer']='1000:100000'
                with patch.object(audit,'rows',side_effect=lambda name:bad if name==source else old(name)):
                    with self.assertRaises(AssertionError):
                        audit.recount_formats()

    def test_unseen_sources(self):
        study=audit.field_comparison()
        for name,summary in study.items():
            self.assertEqual(sum(summary['pair_counts'].values()),48)
            for style in ['width','range']:
                panel=summary[style]['all']
                self.assertEqual(panel['requests'],48)
                self.assertEqual(panel['items'],1536)
                self.assertLessEqual(panel['correct'],panel['keys'])

    def test_protect_fresh_measurement(self):
        old=audit.rows
        tag='bound6lean/range'
        for name in ['wrong_rule','wrong_card','missing_decode']:
            with self.subTest(case=name):
                bad=old(tag)
                r=bad[7]
                if name=='wrong_rule':r['pattern']=r'[0-9]{4}:[0-9]{6}'
                elif name=='wrong_card':r['rows'][0]['positions'][5]+=1
                elif name=='missing_decode':r['rows'][6]['answer']=r['rows'][6]['answer'][1:]
                with patch.object(audit,'rows',side_effect=lambda k:bad if k==tag else old(k)):
                    with self.assertRaises(AssertionError):
                        audit.field_comparison()

    def test_roundtrip_inputs(self):
        rec=audit.prompt_check()
        self.assertEqual(rec['templates'],96)
        self.assertEqual(sum(rec['checks'].values()),576)
        old=audit.rows
        tag='guard6lean/format'
        bad=old(tag)
        bad[3]['rows'][2]['text_sha']='wrong'
        with patch.object(audit,'rows',side_effect=lambda name:bad if name==tag else old(name)):
            with self.assertRaises(AssertionError):
                audit.prompt_check()

    def test_both_rounds_removed(self):
        import omit
        values=list(omit.omitted('scope'))
        self.assertEqual(len(values),32)
        self.assertEqual({r[2]for r in values},{2})
        self.assertEqual({r[3]for r in values},{62})
        self.assertEqual(round(100*min(r[-1]for r in values),2),106.42)
        self.assertEqual(round(100*max(r[-1]for r in values),2),135.44)

if __name__ == '__main__':
    unittest.main(verbosity=2)
