import pandas as pd
import re
import nltk
from nltk.tokenize import word_tokenize
from nltk import pos_tag
from nltk.corpus import stopwords, wordnet
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
import matplotlib.pyplot as plt

# 1. Load and Prepare Dataset
# Assumes "Twitter_Data.csv" is in your working directory [cite: 1041]
data = pd.read_csv("Twitter_Data.csv")
data = data.drop('category', axis=1) [cite: 1043]
data['clean_text'] = data['clean_text'].astype(str).str.strip() [cite: 1045]

# 2. Text Cleaning [cite: 1054]
def clean(text):
    # Removes all special characters and numericals 
    text = re.sub('[^A-Za-z]+', ' ', text)
    return text

data['Reviews'] = data['clean_text'].apply(clean) [cite: 1060]

# 3. Setup NLTK Resources [cite: 1064, 1067, 1069]
nltk.download('punkt')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('averaged_perceptron_tagger')

# POS tagger dictionary mapping 
pos_dict = {'J': wordnet.ADJ, 'V': wordnet.VERB, 'N': wordnet.NOUN, 'R': wordnet.ADV}

# 4. Tokenization, Stopword Removal, and POS Tagging [cite: 1078]
def token_stop_pos(text):
    tags = pos_tag(word_tokenize(text)) [cite: 1079]
    newlist = []
    for word, tag in tags:
        if word.lower() not in set(stopwords.words('english')): [cite: 1083]
            newlist.append(tuple([word, pos_dict.get(tag[0])]))
    return newlist

data['POS tagged'] = data['Reviews'].apply(token_stop_pos) [cite: 1085]

# 5. Lemmatization [cite: 1090, 1092]
wordnet_lemmatizer = WordNetLemmatizer() [cite: 1091]

def lemmatize(pos_data):
    lemma_rew = ""
    for word, pos in pos_data:
        if not pos:
            lemma = word
            lemma_rew = lemma_rew + " " + lemma [cite: 1097]
        else:
            lemma = wordnet_lemmatizer.lemmatize(word, pos=pos) [cite: 1099]
            lemma_rew = lemma_rew + " " + lemma [cite: 1100]
    return lemma_rew

data['Lemma'] = data['POS tagged'].apply(lemmatize) [cite: 1102]

# 6. Sentiment Analysis using TextBlob [cite: 1105, 1106]
def getPolarity(Review):
    return TextBlob(Review).sentiment.polarity [cite: 1112]

def analysis(score):
    if score < 0:
        return 'Sad' [cite: 1115, 1116]
    elif score == 0:
        return 'Neutral' [cite: 1117, 1118]
    else:
        return 'Happy' [cite: 1119, 1120]

data['Polarity'] = data['Lemma'].apply(getPolarity) [cite: 1126]
data['Analysis'] = data['Polarity'].apply(analysis) [cite: 1126]

# 7. Print Results and Visualization [cite: 1127, 1129]
tb_counts = data.Analysis.value_counts()
print(tb_counts) [cite: 1128]

plt.figure(figsize=(10, 7)) [cite: 1133]
plt.pie(tb_counts.values, labels=tb_counts.index, explode=(0, 0, 0.25), autopct='%1.1f%%', shadow=False) [cite: 1134]
plt.title("Sentiment Analysis Using TextBlob")
plt.show()
