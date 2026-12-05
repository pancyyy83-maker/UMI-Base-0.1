import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from project import ROOT, codec, encode_prompt, Schedule


class InputContract(unittest.TestCase):
    def setUp(self):
        self.tok = codec()
        self.prompt = 'Cast: 2 Rosa, 0 Ada, 3 Finn, 1 Lea.\nNumber of Ada? 0-3 cast='

    def test_cast_indexes_use_printed_digits(self):
        ids, positions, body = encode_prompt(self.prompt, self.tok)
        self.assertEqual([self.tok.decode([ids[i]]).strip() for i in positions],
                         ['Ada', 'Lea', 'Rosa', 'Finn'])
        self.assertEqual(ids[0], self.tok.token_to_id('<eos>'))
        self.assertEqual(self.tok.decode(ids[body:]), 'Number of Ada? 0-3 cast=')
        self.assertEqual(self.tok.decode([ids[-1]]), '=')
        self.assertTrue(all(p < body for p in positions))

    def test_rejects_ambiguous_and_labeled_input(self):
        for p in (self.prompt.replace('1 Lea', '1 Ada'), self.prompt.replace('1 Lea', '3 Lea'),
                  self.prompt + '0', self.prompt.replace('Cast:', 'Cast')):
            with self.assertRaises(ValueError):
                encode_prompt(p, self.tok)

    def test_schedule_can_resume_across_epoch(self):
        groups = {'lookup': [5, 7, 9]}
        a, b = Schedule(groups, {'lookup': 2}, 17), Schedule(groups, {'lookup': 2}, 17)
        values = [a.at(i).tolist() for i in range(6)]
        self.assertEqual(values[4], b.at(4).tolist())
        self.assertEqual(sorted((values[0]+values[1])[:3]), [5, 7, 9])


if __name__ == '__main__':
    unittest.main()
