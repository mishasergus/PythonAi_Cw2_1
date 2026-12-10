import spacy
from spacy.matcher import Matcher
import csv

model = spacy.load("uk_core_news_sm")

rule = model.add_pipe("entity_ruler", before="ner")

patterns = [
        {"label": label, "pattern": phrase}
        for label, phrases in {
            "LANGUAGE": [
                "Python",
                "Java",
                "JavaScript",
                "TypeScript",
                "C++",
                "C#",
                "Ruby",
                "PHP",
                "Swift",
                "Kotlin",
                "Go",
                "Rust",
                "SQL",
            ],
            "TECHNOLOGY": [
                "штучний інтелект",
                "машинне навчання",
                "глибоке навчання",
                "нейронні мережі",
                "обробка природної мови",
                "комп'ютерне бачення",
                "робототехніка",
                "інтернет речей",
                "блокчейн",
                "хмарні обчислення",
                "квантові обчислення",
                "віртуальна реальність",
                "доповнена реальність",
            ],
            "TOOL": [
                "Git",
                "GitHub",
                "Docker",
                "Kubernetes",
                "Visual Studio Code",
                "Visual Studio",
                "PyCharm",
                "Jupyter",
                "Linux",
                "Windows",
            ],
            "DATABASE": [
                "PostgreSQL",
                "MySQL",
                "SQLite",
                "MongoDB",
                "Redis",
                "Oracle Database",
                "Microsoft SQL Server",
            ],
            "FRAMEWORK": [
                "Django",
                "Flask",
                "FastAPI",
                "React",
                "Angular",
                "Vue.js",
                "Spring",
                "Express",
                "TensorFlow",
                "PyTorch",
            ],
        }.items()
        for phrase in phrases
]

rule.add_patterns(patterns)

text ="""
Microsoft Corporation (укр. Майкрософт Корпорейшн, Корпорація Майкрософт) — багатонаціональна з американським корінням корпорація комп'ютерних технологій зі 124 тис. працівників у 102 країнах (2017 р.), є найбільшою у світі компанією-виробником програмного забезпечення. Головний офіс розташований у корпоративному кампусі в Редмонді (Вашингтон, США).


Штаб-квартира Майкрософт у Аргентині
Найпопулярнішими продуктами корпорації є операційні системи Microsoft Windows та офісний пакет Microsoft Office. Microsoft володіє значними компаніями в інших частинах ринку, як от кабельна телевізійна мережа MSNBC, інтернет-портал MSN і мультимедійна енциклопедія Microsoft «Encarta». Компанія також продає апаратне забезпечення, наприклад, комп'ютерні миші Microsoft, а також такі розважальні продукти, як Xbox, Xbox 360, Xbox One, Xbox Series X/S та MSN TV.

Назва «Microsoft» означає програми для мікрокомп'ютерів, що зараз часто зменшують до двох літер — МС (або англ. MS).

"""
matcher = Matcher(model.vocab)

new_vocab = [[{"LOWER": {"IN": ["python", "програмування"]}}]]
matcher.add("LANGUAGE", new_vocab)

text2 = """
Python (найчастіше вживане прочитання — «Па́йтон», запозичено назву[5] з британського шоу Монті Пайтон) — інтерпретована об'єктно-орієнтована мова програмування високого рівня із суворою динамічною типізацією[6]. Розроблена на початку 1990-х років Гвідо ван Россумом. Структури даних високого рівня разом із динамічною семантикою та динамічним зв'язуванням роблять її привабливою для швидкої розробки програм, а також як засіб поєднування наявних компонентів. Python підтримує модулі та пакети модулів, що сприяє модульності та повторному використанню коду. Інтерпретатор Python та стандартні бібліотеки доступні як у скомпільованій, так і у вихідній формі на всіх основних платформах. В мові програмування Python підтримується кілька парадигм програмування, зокрема: об'єктно-орієнтована, процедурна, аспектно-орієнтована та функціональна.
"""


text_to_model = model(text)
text_to_model2 = model(text2)
final_doc = model(text2)
print("Text processed by spaCy model:")
for i in final_doc.ents:
    print(i.text, i.label_)
print("--------------------------------")

text_after_match2 = matcher(text_to_model2)


print("Text processed by spaCy model:")
print(text_to_model2)
print("--------------------------------")
for i, start, end in text_after_match2:
    print(text_to_model2[start:end].text)


# user_text = input("Введіть текст для пошуку ключових слів: ")
# user_doc = model(user_text)
# print("Ключові слова знайдені у введеному тексті:")
# print(user_doc)
# for i in user_doc.ents:
#     print(i.text, i.label_)



model2 = spacy.load("uk_core_news_sm")
rule = model2.add_pipe(
    "entity_ruler",
    before="ner",
    config={"overwrite_ents": True},
)

skills = [
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    "Ruby",
    "PHP",
]
important_skills = ["Python", "C++", "C#"]

patterns = []
def update_patterns():
    global patterns, rule
    patterns = [
        {"label": "SKILL", "pattern": skill} for skill in skills
    ] + [
        {"label": "IMPORTANT_SKILL", "pattern": skill} for skill in important_skills
    ]
    if "entity_ruler" in model2.pipe_names:
        model2.remove_pipe("entity_ruler")
    rule = model2.add_pipe(
        "entity_ruler",
        before="ner",
        config={"overwrite_ents": True},
    )
    rule.add_patterns(patterns)
update_patterns()


choice = -1

def add_important_skill(skill):
    if skill not in skills:
        raise ValueError(f"Навичка '{skill}' не існує в списку навичок")
    if skill in important_skills:
        raise ValueError(f"Навичка '{skill}' вже додана як обов'язкова")
    important_skills.append(skill)
    update_patterns()

def remove_important_skill(skill):
    if skill not in important_skills:
        raise ValueError(f"Навичка '{skill}' не додана як обов'язкова")
    important_skills.remove(skill)
    update_patterns()

def check_resume():
    with open("resume.txt", "r", encoding="utf-8") as f:
        resume_text = f.read()
    resume_doc = model2(resume_text)
    texts = [[ent.text, ent.label_] for ent in resume_doc.ents]
    dict = {}
    x = [ent.text for ent in resume_doc.ents]
    for skill in important_skills:
        print(skill)
        if skill in x:
            dict[skill] = "found"
            print(f"Обов'язкова навичка '{skill}' знайдена у резюме")
        else:
            dict[skill] = "not found"
            print(f"Обов'язкова навичка '{skill}' не знайдена у резюме")

    with open("data/resume_check_results.csv", "w", newline="", encoding="utf-8") as csvfile:
        fieldnames = ["skill", "found"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for skill, found in dict.items():
            writer.writerow({"skill": skill, "found": found})

        for skill in texts:
            print(skill)
            if skill[0] not in important_skills and skill[1] == "SKILL":
                writer.writerow({"skill": skill[0], "found": "not in skills list"})

        fieldnames = ["percentage", "total_skills", "found_skills"]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        total_skills = len(important_skills)
        found_skills = sum(1 for skill in important_skills if skill in x)
        percentage = (found_skills / total_skills) * 100 if total_skills > 0 else 0
        writer.writerow({"percentage": percentage, "total_skills": total_skills, "found_skills": found_skills})


while choice != 0:
    print("1. Додати обов'язкову навичку")
    print("2. Видалити обов'язкову навичку")
    print("3. Перевірити резюме")
    print("0. Вийти")

    try:
        choice = int(input("Виберіть дію: "))

        if choice == 1:
            skill = input("Введіть навичку для додавання як обов'язкову: ")
            try:
                add_important_skill(skill)
                print(f"Навичка '{skill}' додана як обов'язкова")
            except ValueError as e:
                print(e)
        elif choice == 2:
            skill = input("Введіть навичку для видалення з обов'язкових: ")
            try:
                remove_important_skill(skill)
                print(f"Навичка '{skill}' видалена з обов'язкових")
            except ValueError as e:
                print(e)
        elif choice == 3:
            check_resume()
    except ValueError:
        print("Будь ласка, введіть число.")
        continue









