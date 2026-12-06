from gensim.models import Word2Vec
import nltk
from torch._export.db.examples import user_input_mutation
from transformers import pipeline


couples = [
    "cat animal pat friendly pet",
    "dog animal pat loyal friend",
    "bird animal fly high sky",
    "wolf animal howl pack forest",
    "bear animal roar claw woods",
    "horse animal run saddle field",
    "lion animal mane pride savanna",
    "fish animal swim fin water",
    "frog animal jump pond green",
    "owl animal hunt night branch",
    "fox animal tail clever den",
    "rabbit animal hop burrow carrot",
    "eagle animal soar talons cliff",
    "deer animal graze antlers meadow",
    "tiger animal stripe jungle hunt",
]

corpus = [s.split(" ") for s in couples]

model = Word2Vec(sentences=corpus, vector_size=50, window=2, min_count=1, workers=1, epochs=100)

print("nOfWords: ", len(list(model.wv.index_to_key)))

print("nOfWords: ", list(model.wv.index_to_key))

for i in range(5):
    word = model.wv.index_to_key[i]
    vec = model.wv.get_vector(i)
    print(f"{i} ({word}): {vec}")

################################
gen_model1 = pipeline("text-generation", model="gpt2")
gen_model2 = pipeline("text-generation", model="microsoft/DialoGPT-small")
gen_model3 = pipeline("text-generation", model="gpt2-medium")

user_input = input("Введіть ваш запит: ")

result1 = gen_model1(user_input, max_new_tokens=50)
result2 = gen_model2(user_input, max_new_tokens=50)
result3 = gen_model3(user_input, max_new_tokens=50)

print("Результат генерації тексту (GPT-2):", result1[0]["generated_text"])
print("Результат генерації тексту (GPT-Neo 125M):", result2[0]["generated_text"])
print("Результат генерації тексту (OPT 125M):", result3[0]["generated_text"])