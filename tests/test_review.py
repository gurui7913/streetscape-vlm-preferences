import importlib.util,json,tempfile,unittest,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'scripts'))
import reproduce_results as repro
import verify_release
class ReviewChecks(unittest.TestCase):
 def test_parser_distinguishes_ambiguous_and_recoverable_output(self):
  p=repro.forced_choice_parser();self.assertEqual(p({0:['A',' B ','A and B','Neither']},verbose=False)[0],['A','B','unparseable','unparseable'])
 def test_ba_is_mapped_back_to_image_identity(self):
  rows=[{'raw':'A','order':'AB'},{'raw':'B','order':'BA'}]
  self.assertEqual(repro.pooled_counts(rows,repro.forced_choice_parser()),(2.,0.,0))
 def test_half_votes_are_not_valid_ab_answers(self):
  rows=[{'raw':'A','order':'AB'},{'raw':'Neither','order':'AB'}]
  self.assertEqual(repro.pooled_counts(rows,repro.forced_choice_parser()),(1.5,.5,1));self.assertEqual(repro.strict_order(rows),1.)
 def test_bootstrap_and_soft_log_loss(self):
  self.assertEqual(repro.bootstrap([.2,.2]),[.2,.2]);self.assertAlmostEqual(repro.logloss(.5,.5),.6931471805599453)
 def test_duplicate_completed_response_is_rejected(self):
  original=repro.lines
  def duplicate(path):
   rows=original(path)
   if str(path).endswith('round_00/responses.jsonl') or str(path).endswith('round_00\\responses.jsonl'):rows[1]=rows[0]
   return rows
  with patch.object(repro,'lines',side_effect=duplicate):
   with self.assertRaisesRegex(ValueError,'Duplicate completed response'):repro.audit()
 def test_cleared_fixed_fit_parameters_are_rejected(self):
  original=repro.read
  def corrupt(path):
   x=original(path)
   if str(path).endswith('ALL_FITTED_UTILITIES.json'):x[0]['utilities']={}
   return x
  with patch.object(repro,'read',side_effect=corrupt):
   with self.assertRaisesRegex(ValueError,'Fixed-data utility identity'):repro.audit()
 def test_malformed_final_graph_is_rejected(self):
  original=repro.read
  def corrupt(path):
   x=original(path)
   if 'data' in str(path) and 'general' in str(path) and str(path).endswith('final_fit.json'):x['graph_after']=[{}]*len(x['graph_after'])
   return x
  with patch.object(repro,'read',side_effect=corrupt):
   with self.assertRaisesRegex(ValueError,'Malformed final graph'):repro.audit()
 def test_reversed_inferred_label_is_rejected(self):
  original=repro.read
  def corrupt(path):
   x=original(path)
   if 'data' in str(path) and 'general' in str(path) and str(path).endswith('final_fit.json'):x['pseudolabels'][0]['probability_A']=1-x['pseudolabels'][0]['probability_A']
   return x
  with patch.object(repro,'read',side_effect=corrupt):
   with self.assertRaisesRegex(ValueError,'Reversed inferred-label'):repro.audit()
 def test_checksum_failure_is_rejected(self):
  import hashlib
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'provenance').mkdir();(root/'x.txt').write_text('original');digest=hashlib.sha256((root/'x.txt').read_bytes()).hexdigest()
   (root/'provenance/RELEASE_SHA256.json').write_text(json.dumps({'files':[{'path':'x.txt','sha256':digest}]}))
   self.assertEqual(verify_release.verify(root),1);(root/'x.txt').write_text('tampered')
   with self.assertRaisesRegex(ValueError,'changed release file'):verify_release.verify(root)
 def test_all_saved_scientific_results(self):
  result,pairs=repro.audit();self.assertEqual(result['real_response_count'],19860);self.assertEqual(len(pairs),63);self.assertEqual(result['fixed_data_fits_checked'],60)
if __name__=='__main__':unittest.main()
