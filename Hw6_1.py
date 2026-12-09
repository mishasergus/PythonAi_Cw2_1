from gensim.models import Word2Vec
import nltk
from torch._export.db.examples import user_input_mutation
from torch.xpu import temperature
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

import speech_recognition as sr
import sounddevice as sd

import tkinter as tk
from tkinter import ttk

#from Cw6_1 import result
#
# couples = [
#     "cat animal pat friendly pet",
#     "dog animal pat loyal friend",
#     "bird animal fly high sky",
#     "wolf animal howl pack forest",
#     "bear animal roar claw woods",
#     "horse animal run saddle field",
#     "lion animal mane pride savanna",
#     "fish animal swim fin water",
#     "frog animal jump pond green",
#     "owl animal hunt night branch",
#     "fox animal tail clever den",
#     "rabbit animal hop burrow carrot",
#     "eagle animal soar talons cliff",
#     "deer animal graze antlers meadow",
#     "tiger animal stripe jungle hunt",
# ]
#
# corpus = [s.split(" ") for s in couples]
#
# model = Word2Vec(sentences=corpus, vector_size=50, window=2, min_count=1, workers=1, epochs=100)
#
# print("nOfWords: ", len(list(model.wv.index_to_key)))
# print("nOfWords: ", list(model.wv.index_to_key))
#
# for i in range(5):
#     word = model.wv.index_to_key[i]
#     vec = model.wv.get_vector(i)
#     print(f"{i} ({word}): {vec}")

################################
# gen_model1 = pipeline("text-generation", model="gpt2")
# gen_model2 = pipeline("text-generation", model="microsoft/DialoGPT-small")
# gen_model3 = pipeline("text-generation", model="gpt2-medium")
#
#user_input = input("Введіть ваш запит: ")
#
# result1 = gen_model1(
#     user_input,
#     max_new_tokens=50,
#     num_return_sequences=5,
#     do_sample=True,
#     temperature=0.7,
#     repetition_penalty=1.2,
#     return_full_text=False
# )
# result2 = gen_model2(user_input, max_new_tokens=50)
# result3 = gen_model3(user_input, max_new_tokens=50)
# for i in range(5):
#     print(f"Результат генерації тексту (GPT-2) {i+1}: {result1[i]['generated_text']}")
# print("Результат генерації тексту (GPT-Neo 125M):", result2[0]["generated_text"])
# print("Результат генерації тексту (OPT 125M):", result3[0]["generated_text"])


# recognizer = sr.Recognizer()
# fs = 16000
#
# print(sd.query_devices())
# sd.default.device = 1
#
# print("Говоріть 5 секунд...")
# data = sd.rec(int(5 * fs), samplerate=fs, channels=1, dtype="int16")
# sd.wait()
#
# audio = sr.AudioData(data.tobytes(), fs, 2)
#
# try:
#     text = recognizer.recognize_google(audio, language="en-US")
#     n_of_tokens = int(input("Введіть кількість токенів для генерації: "))
#     n_of_answers = int(input("Введіть кількість відповідей для генерації: "))
#     temperature = float(input("Введіть температуру для генерації (0.0 - 1.0): "))
#     result = gen_model1(
#         text,
#         max_new_tokens=n_of_tokens,
#         num_return_sequences=n_of_answers,
#         do_sample=True,
#         temperature=temperature,
#         repetition_penalty=1.2,
#         return_full_text=False
#     )
#     for i in range(n_of_answers):
#         print(f"Результат генерації тексту (GPT-2) {i+1}: {result[i]['generated_text']}")
# except sr.UnknownValueError:
#     text = ""
#     print("Не вдалося розпізнати мову")
# except sr.RequestError as e:
#     text = ""
#     print(f"Помилка сервісу: {e}")
# except ValueError as ve:
#     print(f"Помилка введення: {ve}")




# model_name = "google-t5/t5-small"
# tokenizer = AutoTokenizer.from_pretrained(model_name)
# model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
#
# user_input = input("Введіть ваше запитання: ")
#
# context = """
# Python is a high-level, general-purpose programming language known for readable, English-like syntax and versatility. Created by Guido van Rossum and first released in 1991, it is free, open source, and runs on Windows, macOS, and Linux.
#
# Key Features
#
# • Readable syntax: Uses indentation instead of curly braces to define code blocks, making code easier to write and maintain.
# • Multi-paradigm: Supports object-oriented, procedural, and functional programming.
# • Dynamic typing and memory management: Determines variable types at runtime and handles memory automatically through reference counting and garbage collection.
# • Rich ecosystem: Includes a large built-in standard library plus third-party packages like NumPy, Pandas, PyTorch, TensorFlow, Django, and Flask.
#
# Common Usage Examples
#
# • Artificial intelligence and machine learning: Training models and building AI workflows with libraries like NumPy, PyTorch, TensorFlow, and scikit-learn.
# • Data analysis and visualization: Cleaning, analyzing, and plotting data using Pandas, NumPy, and Matplotlib.
# • Web development: Building server-side web applications and APIs with frameworks like Django and Flask.
# • Automation and scripting: Automating repetitive files, browser, or system tasks.
# • Software prototyping and "glue" code: Rapidly testing ideas and connecting components written in other languages like C or C++.
#
# Synonyms and Related Terms
#
# • There is no direct synonym for the programming language Python itself.
# • Related terms: Scripting language, interpreted language, general-purpose language, or "glue language" (when used to connect other software components).
# • Other meanings: In zoology, a python is a type of large non-venomous constrictor snake.
# """
#
# text = f"question: {user_input} context: {context}"
#
# tokens = tokenizer(text, return_tensors="pt")
#
# result = model.generate(
#     **tokens,
#     max_new_tokens=200
# )
#
# translated_text = tokenizer.decode(
#     result[0],
#     skip_special_tokens=True
# )
# print(translated_text)
