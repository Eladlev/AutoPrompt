import json
import unittest
from io import StringIO
from unittest.mock import patch

from easydict import EasyDict
from openai.resources.chat.completions import Completions

from benchmark_optimizer import BenchmarkOptimizer
from utils.config import load_yaml


def completion(content, **fields):
    message = {'role': 'assistant', 'content': content, **fields}
    return {'choices': [{'message': message, 'finish_reason': 'stop'}]}


def suggestion(prompt):
    return completion(None, tool_calls=[{
        'id': 'call_1',
        'type': 'function',
        'function': {
            'name': 'Suggested_Prompt',
            'arguments': json.dumps({'prompt': prompt, 'score': 1.0})
        }
    }])


class BenchmarkPatienceTest(unittest.TestCase):
    def setUp(self):
        config = load_yaml('config/config_benchmark.yml')
        config.llm = EasyDict(type='OpenAI', name='gpt-4', openai_api_key='offline')
        config.predictor.config.llm = config.llm
        config.stop_criteria.patience = 0
        config.meta_prompts.warmup = 1
        self.optimizer = BenchmarkOptimizer(config, 'Classify the text', 'Initial')
        self.dataset = StringIO('text,annotation\nexample,Yes\n')

    def test_improvement_resets_patience_and_a_plateau_still_stops(self):
        responses = [
            completion('Sample 0: No'), completion('Analysis'), suggestion('Improved'),
            completion('Sample 0: Yes'), completion('Analysis'), suggestion('Tied'),
            completion('Sample 0: Yes'), completion('Analysis'),
        ]
        with patch.object(Completions, 'create', side_effect=responses):
            result = self.optimizer.run(self.dataset, num_steps=4)

        self.assertEqual([step['score'] for step in result['history']], [0.0, 1.0, 1.0])
        self.assertEqual(result['best_prompt'], 'Improved')

    def test_budget_stop_keeps_the_best_score_from_the_stopping_step(self):
        self.optimizer.config.stop_criteria.max_usage = 0.001
        prediction = completion('Sample 0: Yes')
        prediction['model'] = 'gpt-4'
        prediction['usage'] = {'prompt_tokens': 100, 'completion_tokens': 1, 'total_tokens': 101}

        with patch.object(Completions, 'create', side_effect=[prediction, completion('Analysis')]):
            result = self.optimizer.run(self.dataset, num_steps=2)

        self.assertEqual(result['num_iterations'], 1)
        self.assertEqual(result['best_score'], 1.0)
