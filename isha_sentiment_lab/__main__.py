from .model import SentimentLab, SAMPLE_DATA
if __name__=="__main__":
    lab=SentimentLab().fit(SAMPLE_DATA)
    for text in ["I love this amazing product","Terrible, broken and awful","Great quality, very happy"]:
        print(text,"->",lab.predict(text))
    print("train accuracy:",lab.evaluate(SAMPLE_DATA))
