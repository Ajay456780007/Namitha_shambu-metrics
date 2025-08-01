import pandas as pd
import re
import string
import emoji
from keras_preprocessing.text import Tokenizer
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
tqdm.pandas()
from deep_translator import GoogleTranslator
from nltk.corpus import stopwords
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from Sub_Functions.GAN import GAN
from Models.Clip_ViT_Embedding import CLIP_ViT_Embedding
#Load Dataset
def load_dataset(dev_path, train_path):
    df_dev = pd.read_csv(dev_path, sep='\t')
    df_train = pd.read_csv(train_path, sep='\t')
    combined_df = pd.concat([df_dev, df_train], ignore_index=True)
    return combined_df


#  Load  Stopwords
def load_stopwords(filepath):
    with open(filepath, 'r', encoding='utf-8') as f:
        stopwords = f.read().splitlines()
    return set(stopwords)


#  Emoji Removal
def remove_emojis(text):
    return emoji.replace_emoji(text, replace='')


#  Email Removal
def remove_emails(text):
    return re.sub(r'\S+@\S+', '', text)


#  Punctuation and Special Character Removal (Retain Kannada letters)
def remove_punctuations(text):
    # Remove English punctuation and other symbols
    text = re.sub(r'[^\w\s\u0C80-\u0CFF]', '', text)  # Retain Kannada Unicode range
    return text


#  Stopword Removal
def remove_stopwords(text, stopwords):
    words = text.split()
    filtered_words = [word for word in words if word not in stopwords]
    return ' '.join(filtered_words)


#  Combine all preprocessing steps
def preprocess_text(text, stopwords):
    text = str(text).lower()                     # Lowercase
    text = remove_emails(text)                  # Remove emails
    text = remove_emojis(text)                  # Remove emojis
    text = remove_punctuations(text)            # Remove punctuation/special characters
    text = remove_stopwords(text, stopwords)    # Remove stopwords
    return text.strip()



def Preprocessing(DB):
    import numpy as np
    if DB=="Tamil":
        data=load_dataset("Dataset/Tamil/tamil_sentiment_full_dev.tsv","Dataset/Tamil/tamil_sentiment_full_train.tsv")
        data=data[:1000]
        unique, count = np.unique(data, return_counts=True)
        print(unique)
        print(count)
        data["category"]=data["category"].apply(str.strip)

        print(f"Dataset loaded with {len(data)} rows.")

        Tamil_stopwords=load_stopwords("Stopwords/tamil_stopwords.txt")

        print("Preprocessing text...")

        data['clean_text'] = data['text'].progress_apply(lambda x: preprocess_text(x, Tamil_stopwords))

        print(f"Preprocessing Completed for {DB} Dataset")

        label_encoder= LabelEncoder()

        labels=label_encoder.fit_transform(data["category"])

        num_classes = len(label_encoder.classes_)

        # Suppose data["clean_text"] is your pandas Series of cleaned text
        texts = data["clean_text"].tolist()

        #Initialize tokenizer and fit once
        tokenizer = Tokenizer(oov_token="<OOV>")
        tokenizer.fit_on_texts(texts)

        # Convert all texts to sequences
        X_seq = tokenizer.texts_to_sequences(texts)

        # Get max length from all rows
        max_len = max(len(seq) for seq in X_seq)

        # Pad all sequences to max length
        X_pad = pad_sequences(X_seq, maxlen=max_len, padding="post")

        #  Vocabulary size
        vocab_size = len(tokenizer.word_index) + 1

        GAN(X_pad,labels,num_classes, max_len, vocab_size,tokenizer,DB)

        CLIP_ViT_Embedding(DB)

    if DB=="Kannada":
        data = load_dataset("Dataset/Kan/kannada_sentiment_full_dev.tsv","Dataset/Kan/kannada_sentiment_full_train.tsv")

        data["category"] = data["category"].apply(str.strip)

        print(f"Dataset loaded with {len(data)} rows.")

        Kannada_stopwords = load_stopwords("Stopwords/kannada_stopwords.txt")

        print("Preprocessing text...")

        data['clean_text'] = data['text'].progress_apply(lambda x: preprocess_text(x, Kannada_stopwords))

        print(f"Preprocessing Completed for {DB} Dataset")

    if DB=="Malayalam":
        data = load_dataset("Dataset/Mal/Mal_sentiment_full_dev.tsv","Dataset/Mal/Mal_sentiment_full_train.tsv")

        data["category"] = data["category"].apply(str.strip)

        print(f"Dataset loaded with {len(data)} rows.")


        # Get English stopwords
        english_stopwords = stopwords.words('english')

        # Translate to Malayalam
        translated_stopwords = []
        for word in english_stopwords:
            try:
                translated = GoogleTranslator(source='en', target='ml').translate(word)
                translated_stopwords.append(translated)
            except Exception as e:
                print(f"Error translating {word}: {e}")

        # Save to file
        with open("Stopwords/malayalam_stopwords.txt", "w", encoding="utf-8") as f:
            for word in translated_stopwords:
                f.write(word + "\n")

        print("Translated stopwords saved to malayalam_stopwords.txt")

        malayalam_stopwords = load_stopwords("Stopwords/tamil_stopwords.txt")

        print("Preprocessing text...")

        data['clean_text'] = data['text'].progress_apply(lambda x: preprocess_text(x, malayalam_stopwords))

        print(f"Preprocessing Completed for {DB} Dataset")




