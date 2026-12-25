import unittest
from isha_sentiment_lab import SentimentLab, SAMPLE_DATA
class T(unittest.TestCase):
    def setUp(self): self.lab=SentimentLab().fit(SAMPLE_DATA)
    def test_positive(self):
        self.assertEqual(self.lab.predict("amazing wonderful love")["label"],"positive")
    def test_negative(self):
        self.assertEqual(self.lab.predict("terrible awful hate")["label"],"negative")
    def test_confidence_range(self):
        c=self.lab.predict("great product")["confidence"]; self.assertTrue(0<c<=1)
    def test_train_accuracy_high(self):
        self.assertGreaterEqual(self.lab.evaluate(SAMPLE_DATA),0.85)
    def test_untrained_raises(self):
        with self.assertRaises(ValueError): SentimentLab().predict("hi")
    def test_unknown_words_handled(self):
        self.assertIn(self.lab.predict("zebra quantum xyz")["label"],["positive","negative"])
    def test_top_words(self):
        self.assertTrue(self.lab.top_words("positive"))
if __name__=="__main__": unittest.main()
