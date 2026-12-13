import unittest

from gsm8k import final_answer, split_ids


class GSM8KTests(unittest.TestCase):
    def test_numeric_equivalence(self):
        for text, expected in [
            ("Work used 99.\n#### 1,200.00\n", "1200"), ("#### -0.50", "-0.5"),
            ("#### +.50", "0.5"), ("#### -0.00", "0"), ("#### 3\n#### 7", "7"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(final_answer(text), expected)

    def test_invalid_finals(self):
        for text in ("", "I counted 42", "####", "#### 1,20", "#### 3 or 4", "#### 7 dollars",
                     "#### 8\nAnother line", "#### NaN", "#### 1/2"):
            with self.subTest(text=text):
                self.assertIsNone(final_answer(text))

    def test_holdout_stays_separate_as_train_budget_grows(self):
        small, validation = split_ids(7473, 16, 24)
        large, more_validation = split_ids(7473, 128, 48)
        self.assertEqual(small, large[:16])
        self.assertEqual(validation, more_validation[:24])
        self.assertFalse(set(large) & set(more_validation))


if __name__ == "__main__":
    unittest.main()
