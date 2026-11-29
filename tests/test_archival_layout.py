"""Verify archival boundaries without importing GPU or optimization dependencies."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / 'source/03_Code'
ARCHIVED = ROOT / 'source/archived/03_Code'

def functions(path):
    return {n.name: ast.dump(n) for n in ast.parse(path.read_text(encoding='utf-8')).body
            if isinstance(n, ast.FunctionDef)}

class ArchivalLayout(unittest.TestCase):
    def test_relocated_files_keep_their_original_bytes(self):
        manifest = json.loads((ROOT/'provenance/ARCHIVAL_REORGANIZATION.json').read_text())
        for row in manifest['relocated_files']:
            with self.subTest(path=row['archived_path']):
                self.assertFalse((ROOT/row['original_path']).exists())
                self.assertEqual(hashlib.sha256((ROOT/row['archived_path']).read_bytes()).hexdigest(), row['sha256'])

    def test_active_metrics_keep_the_original_function_bodies(self):
        active = functions(CODE/'svi/analysis_metrics.py')
        for name, filename in [('ranks','research_fit.py'), ('spearman','research_fit.py'),
                               ('paired_compare','research_analysis.py')]:
            self.assertEqual(active[name], functions(ARCHIVED/'svi'/filename)[name])

    def test_active_imports_do_not_require_archived_svi_modules(self):
        for path in (CODE/'svi').glob('*.py'):
            for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
                if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith('svi.'):
                    with self.subTest(path=path.name, dependency=node.module):
                        self.assertTrue((CODE/Path(*node.module.split('.'))).with_suffix('.py').is_file())
        self.assertNotIn('make_split', functions(CODE/'svi/protocol.py'))
        self.assertIn('make_split', functions(ARCHIVED/'svi/legacy_split.py'))

    def test_baseline_lock_includes_relocated_evidence(self):
        lock = json.loads((ROOT/'source/02_Protocol/baseline_lock/LOCAL_BASELINE_SHA256.json').read_text())
        moved = 0
        for row in lock['files']:
            path = (ROOT/'source'/row['path']).resolve()
            self.assertTrue(path.is_relative_to((ROOT/'source').resolve()))
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(), row['sha256'])
            moved += row['path'].startswith('archived/')
        self.assertGreater(moved, 0)

    def test_extracted_metrics_run_without_legacy_fitters(self):
        spec = importlib.util.spec_from_file_location('active_metrics', CODE/'svi/analysis_metrics.py')
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        self.assertEqual(module.ranks({'a':{'mean':2}, 'b':{'mean':2}, 'c':{'mean':1}}), {'a':1.5,'b':1.5,'c':3.0})
        common = dict(target_context='leisure', dataset_id='sample', split_id='heldout')
        left = dict(common, pairs=[dict(a=1,b=2,log_loss=.2,direction_correct=True)])
        right = dict(common, pairs=[dict(a=1,b=2,log_loss=.3,direction_correct=False)])
        result = module.paired_compare(left, right, bootstrap=20)
        self.assertAlmostEqual(result['mean_log_loss_difference_source_minus_target'], -.1)
        self.assertEqual(result['accuracy_difference_source_minus_target'], 1)

if __name__ == '__main__':
    unittest.main()
