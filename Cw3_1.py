import csv
import random
import pandas as pd
from numpy.f2py.auxfuncs import throw_error

# with open("data/students.csv", "w", newline="") as csvfile:
#     writer = csv.writer(csvfile, delimiter=",")
#     writer.writerow(["id","name","age","grade"])
#     writer.writerow([1, "Alice", 20, "A"])
#     writer.writerow([2, "Bob", 21, "B"])
#     writer.writerow([3, "Charlie", 22, "C"])
#     writer.writerow([4, "David", 23, "D"])
#     writer.writerow([5, "Eve", 24, "E"])
#
# with open("data/students.csv", "r", newline="") as csvfile:
#     reader = csv.DictReader(csvfile)
#     for row in reader:
#         print(row["name"])

FIRST_NAMES = [
    "Alice", "Bob", "Charlie", "David", "Eve", "Frank", "Grace", "Henry",
    "Ivy", "Jack", "Karen", "Leo", "Mia", "Nick", "Olivia", "Paul",
    "Quinn", "Rose", "Sam", "Tina", "Uma", "Victor", "Wendy", "Xander",
    "Yara", "Zack"
]

GRADES = ["A", "B", "C", "D", "E"]


def generate_students(count=100, min_age=18, max_age=30, seed=None):
    """
    Генерує список студентів у форматі [id, ім'я, вік, оцінка].

    :param count: кількість записів
    :param min_age: мінімальний вік
    :param max_age: максимальний вік
    :param seed: значення для відтворюваності результату (None — випадково)
    :return: список списків
    """
    rng = random.Random(seed)

    return [
        [i, rng.choice(FIRST_NAMES), rng.randint(min_age, max_age), rng.choice(GRADES)]
        for i in range(1, count + 1)
    ]


students = generate_students(count=100, seed=42)

print(students)

with open("data/studentsData.csv", "w", newline="") as csvfile:
    writer = csv.writer(csvfile, delimiter=",")
    writer.writerow(["id","name","age","grade"])
    writer.writerows(students)

# with open("data/studentShortData.csv", "w", newline="") as csvfile:
#     writer = csv.writer(csvfile, delimiter=",")
#     writer.writerow(["id", "name", "age", "grade"])
#     writer.writerows(students[:10])
#
# with open("data/studentsData.csv", "r", newline="") as csvfile:
#     reader = csv.DictReader(csvfile)
#     print(1)
#     for row in reader:
#         print(row)
# with open("data/studentsData.csv", "r", newline="") as csvfile:
#     reader = csv.DictReader(csvfile)
#     print(2)
#     for row in reader:
#         print(row["name"])
#
# with open("data/studentsData.csv", "r", newline="") as csvfile:
#     reader = csv.DictReader(csvfile)
#     print(3)
#     for row in reader:
#         if int(row["age"]) >= 20 and row["grade"] in ['A', 'B']:
#             print(row)
def createStudent(name, age, grade):
    if grade not in GRADES:
        raise ValueError(f"Invalid grade '{grade}'. Allowed: {GRADES}")
    obj = pd.read_csv("data/studentsData.csv")

    id = obj["id"].max() + 1
    obj.loc[len(obj)] = [id, name, age, grade]
    obj.to_csv("data/studentsData.csv")

def readStudents():
    return pd.read_csv("data/studentsData.csv")

def readStudent(id):
    obj = pd.read_csv("data/studentsData.csv")
    return obj[obj["id"] == id]

def readHighGradeStudents():
    obj = pd.read_csv("data/studentsData.csv")
    return obj[obj["grade"].isin(["A", "B"])]

def readAvgMark():
    obj = pd.read_csv("data/studentsData.csv")
    grades = obj["grade"]
    dict = {}
    for g in grades:
        dict[g] = dict.get(g, 0) + 1
    return max(dict, key=dict.get)

def delStudent(id):
    obj = pd.read_csv("data/studentsData.csv")
    if id not in obj["id"].values:
        raise ValueError(f"Invalid id '{id}'")

    obj = obj[obj["id"] != id]
    obj.to_csv("data/studentsData.csv")



obj = pd.read_csv("data/studentsData.csv")
print(obj)

action = -1

while action != 0:
    try:
        print("CHOOSE AN OPTION")
        print("1-CREATE STUDENT")
        print("2-READ STUDENTS")
        print("3-READ STUDENT")
        print("4-READ HIGH GRATE STUDENTS")
        print("5-READ AVG MARK")
        print("6-DEL STUDENT")

        action = int(input("Enter option: "))

        if action == 0:
            print("Exiting...")
        elif action == 1:
            name = input("Name: ")
            age = int(input("Age: "))
            grade = input("Grade: ")
            createStudent(name, age, grade)
        elif action == 2:
            print(readStudents())
        elif action == 3:
            id = int(input("Id: "))
            print(readStudent(id))
        elif action == 4:
            print(readHighGradeStudents())
        elif action == 5:
            print(readAvgMark())
        elif action == 6:
            id = int(input("Id: "))
            delStudent(id)
        else:
            print()
    except Exception as e:
        print(f"Error: {e}")
