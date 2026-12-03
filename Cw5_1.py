import nltk
import speech_recognition as sr
import sounddevice as sd
from collections import Counter
import numpy as np
from gensim.models import Word2Vec

nltk.download('punkt_tab')
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')
nltk.download('averaged_perceptron_tagger_eng')

# recognizer = sr.Recognizer()
# fs = 16000
#
# print(sd.query_devices())  # список пристроїв
# # sd.default.device = 1    # за потреби виберіть індекс мікрофона
#
# print("Говоріть 5 секунд...")
# data = sd.rec(int(5 * fs), samplerate=fs, channels=1, dtype="int16")
# sd.wait()
#
# audio = sr.AudioData(data.tobytes(), fs, 2)  # 2 байти на семпл (int16)
#
# try:
#     text = recognizer.recognize_google(audio, language="uk-UA")
#     print("Ви сказали:", text)
# except sr.UnknownValueError:
#     text = ""
#     print("Не вдалося розпізнати мову")
# except sr.RequestError as e:
#     text = ""
#     print(f"Помилка сервісу: {e}")
#
#
# tokens = nltk.word_tokenize(text)
# print("Tokens:", tokens)
#
# stop_words = set(nltk.corpus.stopwords.words('english'))
# filtered_tokens = [token for token in tokens if token.lower() not in stop_words]
# print("Filtered Tokens:", filtered_tokens)
#
# corpus = [
#     "I love programming in Python.",
#     "Natural Language Processing is fascinating.",
#     "Speech recognition is a challenging task.",
#     "Machine learning algorithms can be used for text classification.",
#     "Python provides various libraries for NLP tasks."
# ]
#
# all_words = []
#
# for sentence in corpus:
#     sentence_tokens = nltk.word_tokenize(sentence)
#     all_words.extend(sentence_tokens)
# print("All Words:", all_words)
# word_counter = Counter(all_words)
# print("Word Frequencies:", word_counter)
#
# apple = np.array([0.1, 0.8, 0.3])
# banana = np.array([0.2, 0.7, 0.4])
# cat = np.array([0.9, 0.1, 0.5])

corpus = [
    ["cat", "animal", "pat"],
    ["apple", "fruit", "person"],
    ["dog", "animal", "pat"],
    ["car", "road", "transport"],
    ["bird", "animal", "fly"],
    ["banana", "fruit", "person"],
    ["bus", "road", "transport"],
    ["orange", "fruit", "person", "sweet"]
]
model = Word2Vec(sentences=corpus, vector_size=50, window=2, min_count=1, workers=1, epochs=100)

recognizer = sr.Recognizer()
fs = 16000

print(sd.query_devices())  # список пристроїв
# sd.default.device = 1    # за потреби виберіть індекс мікрофона

print("Говоріть 5 секунд...")
data = sd.rec(int(5 * fs), samplerate=fs, channels=1, dtype="int16")
sd.wait()

audio = sr.AudioData(data.tobytes(), fs, 2)  # 2 байти на семпл (int16)

try:
    text = recognizer.recognize_google(audio, language="en-US")
    for _word in text.split(" "):
        if _word in model.wv:
            word = model.wv.most_similar(_word, topn=7)
            print(f"Most similar words to '{_word}':", word)
        else:
            print(f"Word '{_word}' not in vocabulary.")
except sr.UnknownValueError:
    text = ""
    print("Не вдалося розпізнати мову")
except sr.RequestError as e:
    text = ""
    print(f"Помилка сервісу: {e}")

vector_cat = model.wv['cat']
print("Vector for 'cat':", vector_cat)

word = model.wv.most_similar('cat', topn=3)
print("Most similar words to 'cat':", word)

word1 = model.wv.similarity('cat', 'dog')
print("Similarity between 'cat' and 'dog':", word1)

nltk.download("stopwords")
stopwords = set(nltk.corpus.stopwords.words("english"))

def clear_text(text):
    text = text.lower()
    words = text.split()
    return [word for word in words if word not in stopwords]

question_corpus = [
    ["What", "is", "the", "capital", "of", "France"],
    ["Who", "is", "the", "president", "of", "the", "United", "States"],
    ["What", "is", "the", "largest", "ocean", "in", "the", "world"],
    ["How", "many", "continents", "are", "there", "on", "Earth"],
    ["What", "is", "the", "currency", "of", "Japan"]
]

filtered_question_corpus = [clear_text(" ".join(question)) for question in question_corpus]

answers = [
    "The capital of France is Paris.",
    "The president of the United States is Joe Biden.",
    "The largest ocean in the world is the Pacific Ocean.",
    "There are seven continents on Earth.",
    "The currency of Japan is the Japanese Yen."
]

answer_model = Word2Vec(sentences=filtered_question_corpus, vector_size=50, window=2, min_count=1, workers=1, epochs=100)

while True:
    user_question = input("Введіть ваше запитання (або 'exit' для виходу): ")
    if user_question.lower() == 'exit':
        break

    user_word = clear_text(user_question)

    word = []
    for _word in user_word:
        if _word in answer_model.wv:
            word.append(_word)

    best_res = -1
    best_answer = None
    for i, question in enumerate(filtered_question_corpus):
        question_words = []
        for _word in question:
            if _word in answer_model.wv:
                question_words.append(_word)

        if not question_words or not word:
            continue

        similarity = answer_model.wv.n_similarity(word, question_words)

        if similarity > best_res:
            best_res = similarity
            best_answer = answers[i]

    if best_res > 0.5:
        print("Відповідь:", best_answer)
    else:
        print("Вибачте, я не можу знайти відповідь на ваше запитання.")



