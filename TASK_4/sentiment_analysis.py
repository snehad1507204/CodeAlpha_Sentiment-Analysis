import pandas as pd
import matplotlib.pyplot as plt
from textblob import TextBlob
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer
import seaborn as sns

# Download VADER lexicon if not already downloaded
nltk.download('vader_lexicon')

def load_data(filepath):
    df = pd.read_csv(filepath)
    return df

def analyze_sentiment_textblob(text):
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity
    if polarity > 0.1:
        return 'positive'
    elif polarity < -0.1:
        return 'negative'
    else:
        return 'neutral'

def analyze_emotions_vader(text):
    sid = SentimentIntensityAnalyzer()
    scores = sid.polarity_scores(text)
    compound = scores['compound']
    if compound >= 0.5:
        return 'joy'
    elif compound <= -0.5:
        return 'anger'
    elif -0.5 < compound < 0:
        return 'sadness'
    elif 0 < compound < 0.5:
        return 'neutral'
    else:
        return 'neutral'

def analyze_sentiments(df):
    df['Sentiment'] = df['review_text'].apply(analyze_sentiment_textblob)
    df['Emotion'] = df['review_text'].apply(analyze_emotions_vader)
    return df

def visualize_sentiments(df):
    sns.set(style="whitegrid")

    plt.figure(figsize=(8,6))
    sns.countplot(x='Sentiment', data=df, palette='pastel')
    plt.title('Sentiment Distribution')
    plt.savefig('TASK_4/sentiment_distribution.png')
    plt.close()

    plt.figure(figsize=(8,6))
    sns.countplot(x='Emotion', data=df, palette='muted')
    plt.title('Emotion Distribution')
    plt.savefig('TASK_4/emotion_distribution.png')
    plt.close()

def main():
    filepath = 'TASK_4/sample_data.csv'
    df = load_data(filepath)
    df = analyze_sentiments(df)
    df.to_csv('TASK_4/sentiment_analysis_output.csv', index=False)
    visualize_sentiments(df)
    print("Sentiment analysis completed. Outputs saved in TASK_4 folder.")

if __name__ == "__main__":
    main()
