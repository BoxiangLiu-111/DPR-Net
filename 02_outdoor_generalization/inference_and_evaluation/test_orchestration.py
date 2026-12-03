"""Tests for isolated extraction, dataset selection and process failure handling."""
import contextlib
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import zipfile
import run_generalization as runner

class OrchestrationTests(unittest.TestCase):
    def test_only_selected_weights_are_extracted_and_source_archive_is_untouched(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); dest=root/'isolated'
            originals={}
            for _,(archive_name,folder,weight) in runner.PACKAGES.items():
                archive=root/archive_name; archive.parent.mkdir(parents=True,exist_ok=True)
                with tarfile.open(archive,'w') as t:
                    for relative,body in [(weight,b'selected'),('model.py',b'# code'),
                                          ('checkpoints/last.pth',b'wrong'),('data/image.png',b'large image')]:
                        item=tarfile.TarInfo(folder+'/'+relative); item.size=len(body); t.addfile(item,io.BytesIO(body))
                originals[archive]=runner.digest(archive)
            with contextlib.redirect_stdout(io.StringIO()):
                result=runner.extract_models(root,dest)
                self.assertEqual(result,runner.extract_models(root,dest))
            for method,info in result.items():
                out=Path(info['root'])
                self.assertEqual(Path(info['weight']).read_bytes(),b'selected')
                self.assertTrue((out/'model.py').exists())
                self.assertFalse((out/'checkpoints/last.pth').exists())
                self.assertFalse((out/'data/image.png').exists())
            self.assertTrue(all(runner.digest(p)==h for p,h in originals.items()))

    def test_tar_path_traversal_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); name,folder,_=runner.PACKAGES['AOD-Net']
            with tarfile.open(root/name,'w') as t:
                item=tarfile.TarInfo(folder+'/../../escape.py'); item.size=1
                t.addfile(item,io.BytesIO(b'x'))
            with contextlib.redirect_stdout(io.StringIO()),self.assertRaises(ValueError):
                runner.extract_models(root,root/'isolated')
            self.assertFalse((root/'escape.py').exists())

    def test_real_zip_isolated_and_changed_archive_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td); work=root/'work'; work.mkdir()
            archive=root/'outdoor_scenes.zip'
            with zipfile.ZipFile(archive,'w') as z:
                for folder in ('input','GT'):
                    for n in range(24): z.writestr(f'outdoor_scenes/{folder}/{n:03d}.png',f'{folder}{n}')
                z.writestr('../../unwanted.py','do not extract')
            with contextlib.redirect_stdout(io.StringIO()):
                dest=runner.isolate_real_dataset(root,work)
                self.assertEqual(dest,runner.isolate_real_dataset(root,work))
            self.assertEqual(len(list((dest/'input').glob('*.png'))),24)
            self.assertEqual(len(list((dest/'GT').glob('*.png'))),24)
            self.assertFalse((root/'input').exists())
            self.assertFalse((root/'unwanted.py').exists())
            with zipfile.ZipFile(archive,'a') as z: z.writestr('extra.txt','changed')
            with self.assertRaisesRegex(ValueError,'ZIP changed'):
                runner.isolate_real_dataset(root,work)

    def test_dataset_requires_exact_ids_and_rejects_multiple_different_sets(self):
        class FakeImage:
            mode='RGB'; size=(3840,2880)
            def __enter__(self): return self
            def __exit__(self,*a): pass
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            for dataset in ('a','b'):
                for folder in ('input','GT'):
                    p=root/dataset/folder; p.mkdir(parents=True)
                    for n in range(24): (p/f'{n:03d}.png').write_text(str(n))
            with patch('PIL.Image.open',return_value=FakeImage()),contextlib.redirect_stdout(io.StringIO()):
                runner.find_dataset(root)  # Identical copies are allowed.
                (root/'b/input/000.png').write_text('different')
                with self.assertRaisesRegex(ValueError,'Multiple different'):
                    runner.find_dataset(root)
                (root/'a/input/extra.png').write_text('extra')
                (root/'b/input/extra.png').write_text('extra')
                with self.assertRaisesRegex(ValueError,'No exact'):
                    runner.find_dataset(root)

    def test_child_failure_is_fatal_not_reported_as_completion(self):
        import sys
        with contextlib.redirect_stdout(io.StringIO()) as output:
            with self.assertRaisesRegex(RuntimeError,'Child failed'):
                runner.run([sys.executable,'-c','import sys; print("failure evidence"); sys.exit(7)'])
        self.assertIn('failure evidence',output.getvalue())
        self.assertIn('EXIT=7',output.getvalue())

if __name__=='__main__': unittest.main(verbosity=2)
