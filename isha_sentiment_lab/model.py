import math, re
from collections import Counter, defaultdict

def tokenize(t): return re.findall(r"[a-z]+", t.lower())

SAMPLE_DATA=[
 ("I love this, it is amazing and wonderful","positive"),
 ("Great product, very happy and excellent quality","positive"),
 ("Fantastic experience, best purchase ever, highly recommend","positive"),
 ("Beautiful design and smooth performance, I am delighted","positive"),
 ("This is terrible, I hate it, awful quality","negative"),
 ("Worst purchase, broken and disappointing, very bad","negative"),
 ("Horrible service, rude staff, never again","negative"),
 ("Poor quality, waste of money, extremely unhappy","negative"),
]

class SentimentLab:
    """Multinomial Naive Bayes with Laplace smoothing, from scratch."""
    def __init__(self, alpha=1.0):
        self.alpha=alpha; self.class_counts=Counter()
        self.word_counts=defaultdict(Counter); self.vocab=set(); self.trained=False
    def fit(self, data):
        for text,label in data:
            self.class_counts[label]+=1
            for w in tokenize(text):
                self.word_counts[label][w]+=1; self.vocab.add(w)
        self.trained=True; return self
    def _log_prob(self,text,label):
        total=sum(self.class_counts.values())
        score=math.log(self.class_counts[label]/total)
        denom=sum(self.word_counts[label].values())+self.alpha*len(self.vocab)
        for w in tokenize(text):
            score+=math.log((self.word_counts[label][w]+self.alpha)/denom)
        return score
    def predict(self,text):
        if not self.trained: raise ValueError("call fit() first")
        scores={label:self._log_prob(text,label) for label in self.class_counts}
        label=max(scores,key=scores.get)
        # softmax for confidence
        m=max(scores.values()); exps={k:math.exp(v-m) for k,v in scores.items()}
        conf=exps[label]/sum(exps.values())
        return {"label":label,"confidence":round(conf,4),"scores":{k:round(v,3) for k,v in scores.items()}}
    def evaluate(self,data):
        correct=sum(1 for text,label in data if self.predict(text)["label"]==label)
        return round(correct/len(data),4) if data else 0.0
    def top_words(self,label,n=5):
        return self.word_counts[label].most_common(n)
