import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

from indexing.index_semantic import bounded_chunks, commit_shard, decode_chunk, scan_committed
from color.color_encoder import COLOR_DIMENSION


class IndexStorageTests(unittest.TestCase):
    def test_buffer_size_and_row_order(self):
        rows = [dict(row_index=i, width=100, height=100) for i in range(5)]
        chunks = list(bounded_chunks(rows, 4, 80000))
        self.assertEqual([[r['row_index'] for r in c] for c in chunks], [[0, 1], [2, 3], [4]])

    def test_decode_errors_and_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / 'shards').mkdir()
            image = path / 'test.png'
            Image.new('RGB', (12, 12), 'red').save(image)
            rows = [dict(row_index=0, image_id='one', path=str(image)),
                    dict(row_index=1, image_id='two', path=str(path / 'missing.png'))]
            ids, images, errors, _, colors = decode_chunk(rows, 'skip', True)
            self.assertEqual(ids, [0])
            self.assertEqual(len(images), 1)
            self.assertEqual(errors[0]['row_index'], 1)
            self.assertEqual(colors.shape, (1, COLOR_DIMENSION))
            self.assertAlmostEqual(float(np.linalg.norm(colors[0])), 1.0, places=6)
            with self.assertRaises(RuntimeError):
                decode_chunk(rows, 'fail')
            manifest = dict(gallery=dict(selected_rows=4), models=dict(test=dict(dimension=2)), dtype='float32')
            commit_shard(path, 0, rows, ids, {'test': [np.array([[1., 0.]], dtype=np.float32)]}, errors, 'float32')
            (path / 'shards' / 'pending_interrupted').mkdir()
            self.assertEqual(scan_committed(path, manifest), (2, 1, 1))
            commit_shard(path, 2, rows, [2, 3], {'test': [np.eye(2, dtype=np.float32)]}, [], 'float32')
            self.assertEqual(scan_committed(path, manifest), (4, 3, 1))


if __name__ == '__main__':
    unittest.main()
