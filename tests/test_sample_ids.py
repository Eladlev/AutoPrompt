import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from easydict import EasyDict

from dataset.base_dataset import DatasetBase


class SampleIdTest(unittest.TestCase):
    def setUp(self):
        self.config = EasyDict(name='test', records_path=None, label_schema=['Yes', 'No'])
        self.dataset = DatasetBase(self.config)

    def test_appending_after_discard_keeps_the_original_rows(self):
        self.dataset.add(['first', 'discard', 'third'], batch_id=0)
        self.dataset.update(self.dataset[0].assign(annotation=['Yes', 'Discarded', 'No']))

        self.dataset.add(['fourth', 'fifth'], batch_id=1)
        self.dataset.update(self.dataset[1].assign(annotation=['Yes', 'No']))

        self.assertTrue(self.dataset.records['id'].is_unique)
        self.assertEqual(self.dataset[0]['id'].tolist(), [0, 2])
        self.assertEqual(self.dataset[0]['text'].tolist(), ['first', 'third'])
        self.assertEqual(self.dataset[0]['annotation'].tolist(), ['Yes', 'No'])
        self.assertEqual(self.dataset[1]['text'].tolist(), ['fourth', 'fifth'])

    def test_discarded_tail_id_is_not_reused_in_the_next_batch(self):
        self.dataset.records = pd.DataFrame({'id': [0, 1], 'text': ['keep', 'discard'],
                                             'batch_id': 0, 'annotation': None})
        self.dataset.update(self.dataset[0].assign(annotation=['Yes', 'Discarded']))

        self.dataset.add(['next'], batch_id=1)

        self.assertEqual(self.dataset[1]['id'].tolist(), [2])

    def test_imported_ids_are_preserved_when_appending_samples(self):
        self.dataset.records = pd.DataFrame({'id': ['external', '2'], 'batch_id': 0})

        self.dataset.add(['new'], batch_id=1)

        self.assertEqual(self.dataset.records['id'].tolist(), ['external', '2', 3])

    def test_explicit_records_with_nullable_integer_ids(self):
        self.dataset.add(records=pd.DataFrame({'id': pd.Series([0, 3], dtype='Int64'), 'batch_id': 0}))
        self.dataset.add(['new'], batch_id=1)

        self.assertEqual(self.dataset.records['id'].tolist(), [0, 3, 4])

    def test_sparse_ids_survive_a_csv_round_trip(self):
        records = pd.DataFrame({'id': [0, 3], 'text': ['first', 'second'], 'batch_id': 0})
        self.dataset.add(records=records)
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'dataset.csv'
            self.dataset.save_dataset(path)
            restored = DatasetBase(self.config)
            restored.load_dataset(path)
            self.config.records_path = path
            initialized = DatasetBase(self.config)

        for dataset in (restored, initialized):
            dataset.add(['third', 'fourth'], batch_id=1)
            self.assertEqual(dataset[0]['id'].tolist(), [0, 3])
            self.assertTrue(dataset.records['id'].is_unique)
