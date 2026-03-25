import pandas as pd
import numpy as np
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import matplotlib.pyplot as plt

# 1. Load Dataset [cite: 2723]
data = pd.read_csv("Exp-2.csv")

# 2. Text Cleaning Function [cite: 2751, 2753]
def clean(text):
    # Remove Extra Space, Special Symbols and Characters
    text = re.sub('[^A-Za-z]+', ' ', text)
    return text

data['Cleaned Reviews'] = data['Review'].apply(clean)

# 3. Tokenization, Stopword Removal, and POS Tagging [cite: 2760, 2770, 2771]
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

pos_dict = {'J':wordnet.ADJ, 'V':wordnet.VERB, 'N':wordnet.NOUN, 'R':wordnet.ADV}

def token_stop_pos(text):
    tags = pos_tag(word_tokenize(text))
    newlist = []
    for word, tag in tags:
        if word.lower() not in set(stopwords.words('english')):
            newlist.append(tuple([word, pos_dict.get(tag[0])]))
    return newlist

data['POS tagged'] = data['Cleaned Reviews'].apply(token_stop_pos)

# 4. Lemmatization [cite: 2783, 2786]
wordnet_lemmatizer = WordNetLemmatizer()

def lemmatize(pos_data):
    lemma_rew = ""
    for word, pos in pos_data:
        if not pos:
            lemma = word
            lemma_rew = lemma_rew + " " + lemma
        else:
            lemma = wordnet_lemmatizer.lemmatize(word, pos=pos)
            lemma_rew = lemma_rew + " " + lemma
    return lemma_rew

data['Lemma'] = data['POS tagged'].apply(lemmatize)

# 5. VADER Sentiment Analysis [cite: 2813, 2817, 2822]
analyzer = SentimentIntensityAnalyzer()

def vadersentimentanalysis(review):
    vs = analyzer.polarity_scores(review)
    return vs['compound']

data['Vader Sentiment'] = data['Lemma'].apply(vadersentimentanalysis)

def vader_analysis(compound):
    if compound >= 0.5:
        return 'Positive'
    elif compound <= -0.5:
        return 'Negative'
    else:
        return 'Neutral'

data['Vader Analysis'] = data['Vader Sentiment'].apply(vader_analysis)

# 6. Visualization [cite: 2847, 2862]
vader_counts = data['Vader Analysis'].value_counts()

# Pie Chart
plt.figure(figsize=(10, 7))
plt.pie(vader_counts.values, labels=vader_counts.index, autopct='%1.1f%%')
plt.title('VADER Sentiment Distribution')
plt.show()

# Bar Plot
plt.figure(figsize=(10, 7))
plt.bar(vader_counts.index, vader_counts.values, color=['green', 'gray', 'red'])
plt.xlabel('Sentiment Category')
plt.ylabel('Count')
plt.show()
