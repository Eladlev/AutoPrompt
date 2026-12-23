import unittest

from easydict import EasyDict

from dataset.base_dataset import DatasetBase


class DatasetSamplingTest(unittest.TestCase):
    def setUp(self):
        self.dataset = DatasetBase(EasyDict(name='test', records_path=None, label_schema=['Yes', 'No']))

    def test_default_sample_uses_both_available_examples_once(self):
        self.dataset.add(['first', 'second'], batch_id=0)

        sample = self.dataset.sample_records()

        self.assertCountEqual(sample['text'], ['first', 'second'])

    def test_smaller_request_still_samples_without_replacement(self):
        self.dataset.add(['first', 'second', 'third'], batch_id=0)

        sample = self.dataset.sample_records(n=2)

        self.assertEqual(len(sample), 2)
        self.assertTrue(sample['id'].is_unique)

    def test_empty_sample_keeps_the_dataset_columns(self):
        sample = self.dataset.sample_records()

        self.assertTrue(sample.empty)
        self.assertEqual(list(sample.columns), list(self.dataset.records.columns))
