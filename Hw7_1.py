from gensim.models import Word2Vec
import nltk
from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

import speech_recognition as sr
import sounddevice as sd

import tkinter as tk
from tkinter import ttk

gen_model1 = pipeline("text-generation", model="gpt2")




translation_model_name = "google-t5/t5-large"
translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)

search_model_name = "google-t5/t5-small"
search_tokenizer = AutoTokenizer.from_pretrained(search_model_name)
search_model = AutoModelForSeq2SeqLM.from_pretrained(search_model_name)

search_context = """"""

isReported = False

def toggle_report_mode():
    global isReported
    isReported = not isReported
    if isReported:
        report_button.config(text="Finish Report (Add Context)")
        status_label.config(text="Report mode ON: input will be added to search context")
    else:
        report_button.config(text="Report Context")
        status_label.config(text="Report mode OFF: Ready")

def add_context_to_search_context(new_context: str):
    global search_context
    if search_context:
        search_context += " \n " + new_context
    else:
        search_context = new_context

    output_text.config(state="normal")
    output_text.insert(tk.END, f"[Context updated] Current context: {search_context}\n\n")
    output_text.see(tk.END)
    output_text.config(state="disabled")
    status_label.config(text="Context added")

def write_user_input():
    inp = entry_input.get().strip()
    if inp:
        output_text.config(state="normal")
        output_text.insert(tk.END, f"User: {inp}\n\n")
        output_text.see(tk.END)
        output_text.config(state="disabled")
        entry_input.delete(0, tk.END)
        if isReported:
            add_context_to_search_context(inp)
        elif action_var.get() == "Translate":
            translate_text(inp)
        elif action_var.get() == "Search":
            search_text(inp)
        else:
            write_ai_output(inp)


def search_text(inp):
    send_button.config(state="disabled")
    status_label.config(text="Searching...")
    root.update_idletasks()

    try:
        n_of_tokens = int(tokens_spinbox.get())
        n_of_answers = int(answers_spinbox.get())
        temperature = float(temperature_spinbox.get())

        if n_of_tokens < 1 or n_of_answers < 1:
            raise ValueError("The number of tokens and answers must be at least 1.")
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0.")

        text = f"question: {inp} context: {search_context}"
        tokens = search_tokenizer(text, return_tensors="pt")
        result = search_model.generate(
            **tokens,
            max_new_tokens=n_of_tokens,
            num_return_sequences=n_of_answers,
            do_sample=True,
            temperature=temperature,
        )
        output_text.config(state="normal")
        if output_text:
            for i, seq in enumerate(result, start=1):
                answer = search_tokenizer.decode(seq, skip_special_tokens=True).strip()
                print(answer)
                output_text.insert(tk.END, f"AI {i}: {answer}\n\n")
        else:
            output_text.insert(tk.END, "AI: No response was generated.\n\n")
        output_text.see(tk.END)
        output_text.config(state="disabled")
        status_label.config(text="Ready")
    except (ValueError, TypeError) as error:
        status_label.config(text=str(error))
    except Exception as error:
        status_label.config(text=f"Generation error: {error}")
    finally:
        send_button.config(state="normal")


def translate_text(inp):
    send_button.config(state="disabled")
    status_label.config(text="Translating...")
    root.update_idletasks()

    try:
        lang_to_translate = language_combobox.get().strip()
        if not lang_to_translate:
            raise ValueError("Select a target language.")

        match lang_to_translate:
            case "Spanish":
                translation_model_name = "Helsinki-NLP/opus-mt-en-es"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "French":
                translation_model_name = "Helsinki-NLP/opus-mt-en-fr"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "German":
                translation_model_name = "Helsinki-NLP/opus-mt-en-de"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "Italian":
                translation_model_name = "Helsinki-NLP/opus-mt-en-it"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "Portuguese":
                translation_model_name = "Helsinki-NLP/opus-mt-en-pt"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "Polish":
                translation_model_name = "Helsinki-NLP/opus-mt-en-pl"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case "Ukrainian":
                translation_model_name = "Helsinki-NLP/opus-mt-en-uk"
                translation_tokenizer = AutoTokenizer.from_pretrained(translation_model_name)
                translation_model = AutoModelForSeq2SeqLM.from_pretrained(translation_model_name)
            case _:
                raise ValueError("Unsupported target language.")

        final_text = f"translate English to {lang_to_translate}: {inp}"
        tokens = translation_tokenizer(final_text, return_tensors="pt")
        result = translation_model.generate(**tokens, max_new_tokens=100)
        translation_result = translation_tokenizer.decode(result[0], skip_special_tokens=True)

        output_text.config(state="normal")
        output_text.insert(
            tk.END,
            f"Translation ({lang_to_translate}): {translation_result.strip()}\n\n"
        )
        output_text.see(tk.END)
        output_text.config(state="disabled")
        status_label.config(text="Ready")
    except (ValueError, TypeError) as error:
        status_label.config(text=str(error))
    except Exception as error:
        status_label.config(text=f"Translation error: {error}")
    finally:
        send_button.config(state="normal")


def write_ai_output(inp):
    send_button.config(state="disabled")
    status_label.config(text="Generating...")
    root.update_idletasks()

    try:
        n_of_tokens = int(tokens_spinbox.get())
        n_of_answers = int(answers_spinbox.get())
        temperature = float(temperature_spinbox.get())

        if n_of_tokens < 1 or n_of_answers < 1:
            raise ValueError("The number of tokens and answers must be at least 1.")
        if not 0.0 <= temperature <= 1.0:
            raise ValueError("Temperature must be between 0.0 and 1.0.")

        result = gen_model1(
            inp,
            max_new_tokens=n_of_tokens,
            num_return_sequences=n_of_answers,
            do_sample=True,
            temperature=temperature,
            repetition_penalty=1.2,
            return_full_text=False
        )

        output_text.config(state="normal")
        if result:
            for i, item in enumerate(result, start=1):
                output_text.insert(tk.END, f"AI {i}: {item['generated_text'].strip()}\n\n")
        else:
            output_text.insert(tk.END, "AI: No response was generated.\n\n")
        output_text.see(tk.END)
        output_text.config(state="disabled")
        status_label.config(text="Ready")
    except (ValueError, TypeError) as error:
        status_label.config(text=str(error))
    except Exception as error:
        status_label.config(text=f"Generation error: {error}")
    finally:
        send_button.config(state="normal")


root = tk.Tk()
root.title("AI Text Generator")
root.geometry("720x520")
root.minsize(520, 420)

main_frame = ttk.Frame(root, padding=16)
main_frame.pack(fill=tk.BOTH, expand=True)

title_label = ttk.Label(
    main_frame,
    text="AI Text Generator",
    font=("Segoe UI", 16, "bold")
)
title_label.pack(anchor=tk.W, pady=(0, 12))

parameters_frame = ttk.LabelFrame(main_frame, text="Generation settings", padding=10)
parameters_frame.pack(fill=tk.X, pady=(0, 12))

ttk.Label(parameters_frame, text="Tokens:").grid(row=0, column=0, padx=(0, 6))
tokens_spinbox = ttk.Spinbox(parameters_frame, from_=1, to=500, width=8)
tokens_spinbox.set("50")
tokens_spinbox.grid(row=0, column=1, padx=(0, 16))

ttk.Label(parameters_frame, text="Answers:").grid(row=0, column=2, padx=(0, 6))
answers_spinbox = ttk.Spinbox(parameters_frame, from_=1, to=10, width=8)
answers_spinbox.set("5")
answers_spinbox.grid(row=0, column=3, padx=(0, 16))

ttk.Label(parameters_frame, text="Temperature:").grid(row=0, column=4, padx=(0, 6))
temperature_spinbox = ttk.Spinbox(
    parameters_frame,
    from_=0.0,
    to=1.0,
    increment=0.1,
    width=8
)
temperature_spinbox.set("0.7")
temperature_spinbox.grid(row=0, column=5)

translation_frame = ttk.LabelFrame(main_frame, text="Translation settings", padding=10)
translation_frame.pack(fill=tk.X, pady=(0, 12))

ttk.Label(translation_frame, text="Action:").grid(row=0, column=0, padx=(0, 6))
action_var = tk.StringVar(value="Generate")
action_combobox = ttk.Combobox(
    translation_frame,
    textvariable=action_var,
    values=["Generate", "Translate", "Search"],
    state="readonly",
    width=12
)
action_combobox.grid(row=0, column=1, padx=(0, 16))

ttk.Label(translation_frame, text="Target language:").grid(row=0, column=2, padx=(0, 6))
language_combobox = ttk.Combobox(
    translation_frame,
    values=[
        "Ukrainian",
        "German",
        "French",
        "Spanish",
        "Italian",
        "Polish"
    ],
    state="readonly",
    width=16
)
language_combobox.set("Ukrainian")
language_combobox.grid(row=0, column=3)

report_button = ttk.Button(
    translation_frame,
    text="Report Context",
    command=toggle_report_mode,
)
report_button.grid(row=0, column=4)


def update_send_button(*args):
    send_button.config(text=action_var.get())


action_var.trace_add("write", update_send_button)

output_frame = ttk.LabelFrame(main_frame, text="Conversation", padding=8)
output_frame.pack(fill=tk.BOTH, expand=True)

output_scrollbar = ttk.Scrollbar(output_frame)
output_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

output_text = tk.Text(
    output_frame,
    height=12,
    wrap=tk.WORD,
    yscrollcommand=output_scrollbar.set,
    state="disabled"
)
output_text.pack(fill=tk.BOTH, expand=True)
output_scrollbar.config(command=output_text.yview)

input_frame = ttk.Frame(main_frame)
input_frame.pack(fill=tk.X, pady=(12, 0))

entry_input = ttk.Entry(input_frame)
entry_input.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 8))
entry_input.bind("<Return>", lambda event: write_user_input())

send_button = ttk.Button(input_frame, text="Generate", command=write_user_input)
send_button.pack(side=tk.RIGHT)

status_label = ttk.Label(main_frame, text="Ready")
status_label.pack(anchor=tk.W, pady=(8, 0))

entry_input.focus_set()
root.mainloop()