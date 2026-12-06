from torch._export.db.examples import user_input_mutation
from transformers import pipeline

gen_model = pipeline("text-generation", model="gpt2")

user_input = input("Введіть ваш запит: ")
result = gen_model(user_input, max_new_tokens=50)
print("Результат генерації тексту:", result[0]['generated_text'])