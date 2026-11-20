import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression


area = np.array([[30], [45], [60], [75], [90]])
price = np.array([40, 58, 79, 95, 125])

model = LinearRegression().fit(area, price)

# Прогноз для площі 100
pred_area = np.array([[100]])
pred_price = model.predict(pred_area)

print(f"Прогноз ціни для 100 м²: {pred_price[0]:.2f}")
print(f"Коефіцієнт k (нахил): {model.coef_[0]:.2f}")
print(f"Зміщення b (intercept): {model.intercept_:.2f}")
def predict(
    model,
    x_values,
    y_values,
    x_predict,
    title="Лінійна регресія",
    xlabel="X",
    ylabel="Y",
    unit="",
    roun=False
):
    x_min = min(x_values.min(), x_predict) * 0.8
    x_max = max(x_values.max(), x_predict) * 1.2
    x_line = np.linspace(x_min, x_max, 100).reshape(-1, 1)
    y_line = model.predict(x_line)

    unit_suffix = f" {unit}" if unit else ""

    plt.figure(figsize=(8, 5))

    plt.scatter(x_values, y_values, color='blue', label='Реальні дані (навчання)', zorder=3)

    plt.plot(
        x_line,
        y_line,
        color="red",
        linewidth=2,
        label=f"Лінія регресії: y = {model.coef_[0]:.2f}x + ({model.intercept_:.2f})"
    )
    pred_x = np.array([[x_predict]])
    pred_y = model.predict(pred_x)
    if roun:
        pred_y = np.round(pred_y)
    plt.scatter(
        pred_x,
        pred_y,
        color="green",
        s=120,
        marker="*",
        label=f"Прогноз для {x_predict}{unit_suffix} ({pred_y[0]:.1f})",
        zorder=4
    )
    plt.plot([x_predict, x_predict], [min(y_line), pred_y[0]], color='green', linestyle='--', alpha=0.5)
    plt.plot([x_min, x_predict], [pred_y[0], pred_y[0]], color='green', linestyle='--', alpha=0.5)

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend()

    plt.tight_layout()
    plt.show()

# predict(
#     model,
#     area,
#     price,
#     100,
#     title="Лінійна регресія: Залежність ціни від площі",
#     xlabel="Площа (м²)",
#     ylabel="Ціна",
#     unit="м²"
# )
# ram_gb = np.array([[16], [32], [48], [64], [96], [128]])
# ram_price_usd = np.array([249, 499, 739, 949, 2049, 3303])
#
# ram_model = LinearRegression().fit(ram_gb, ram_price_usd)
# print("=== 1. RAM (обсяг ГБ -> ціна, $) ===")
# print(f"k = {ram_model.coef_[0]:.2f}, b = {ram_model.intercept_:.2f}")
# print(f"Прогноз для 256 ГБ: ${ram_model.predict([[256]])[0]:.2f}\n")
# predict(
#     ram_model,
#     ram_gb,
#     ram_price_usd,
#     256,
#     title="Лінійна регресія: Ціна RAM від обсягу",
#     xlabel="Обсяг пам'яті (ГБ)",
#     ylabel="Ціна ($)",
#     unit="ГБ"
# )
#
#
#
# distance_km = np.array([[5], [15], [30], [50], [80], [120]])
# travel_time_min = np.array([14, 28, 48, 72, 108, 155])
#
# time_model = LinearRegression().fit(distance_km, travel_time_min)
# print("=== 2. Поїздка (відстань км -> час, хв) ===")
# print(f"k = {time_model.coef_[0]:.2f} хв/км, b = {time_model.intercept_:.2f} хв")
# print(f"Прогноз для 100 км: {time_model.predict([[100]])[0]:.1f} хв\n")
# predict(
#     time_model,
#     distance_km,
#     travel_time_min,
#     100,
#     title="Лінійна регресія: Час поїздки від відстані",
#     xlabel="Відстань (км)",
#     ylabel="Час у дорозі (хв)",
#     unit="км"
# )
#
#
# lavash_size_cm = np.array([[30], [50], [80], [110], [150]])
# lavash_price_uah = np.array([10.0, 15.0, 24.0, 36.0, 46.0])
#
# lavash_model = LinearRegression().fit(lavash_size_cm, lavash_price_uah)
# print("=== 3. Лаваш (розмір/довжина см -> ціна, грн) ===")
# print(f"k = {lavash_model.coef_[0]:.2f} грн/см, b = {lavash_model.intercept_:.2f} грн")
# print(f"Прогноз для 100 см: {lavash_model.predict([[100]])[0]:.2f} грн")
#
# predict(
#     lavash_model,
#     lavash_size_cm,
#     lavash_price_uah,
#     100,
#     title="Лінійна регресія: Вартість лавашу від розміру",
#     xlabel="Розмір (см)",
#     ylabel="Ціна (грн)",
#     unit="см"
# )

marks_number_n = np.array([[1], [2], [4], [5], [8], [10], [14], [18], [25], [40]])
is_passed_bool = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

marks_number_n = np.array([[1], [2], [4], [5], [8], [10], [14], [18], [25], [40]])
is_passed_bool = np.array([0, 0, 0, 1, 1, 1, 1, 1, 1, 1])

marks_model = LinearRegression().fit(marks_number_n, is_passed_bool)
print("=== 4. Атестація (кількість оцінок -> факт атестації 0/1) ===")
print(f"k = {marks_model.coef_[0]:.4f} /оцінку, b = {marks_model.intercept_:.4f}")
print(f"Прогноз для 3 оцінок: {marks_model.predict([[3]])[0]:.0f}")

predict(
    marks_model,
    marks_number_n,
    is_passed_bool,
    3,
    title="Лінійна регресія: Атестація від кількості оцінок",
    xlabel="Кількість оцінок (шт.)",
    ylabel="Атестований (0 — ні, 1 — так)",
    unit="оцінок",
    roun=True
)