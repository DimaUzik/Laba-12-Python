import os

import matplotlib

matplotlib.use("Agg")  # без вікна, графіки лише зберігаються у файли
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "images")
LABELS = {0: "Здоровий", 1: "Хворий"}
PALETTE = {"Здоровий": "#4c9f70", "Хворий": "#d1495b"}


def load_data():
    """Heart Disease з UCI (id=45): ознаки + діагноз у стовпці disease (0 здоровий, 1 хворий)."""
    ds = fetch_ucirepo(id=45)
    df = pd.concat([ds.data.features, ds.data.targets], axis=1)
    df["disease"] = (df["num"] > 0).astype(int)
    df["status"] = df["disease"].map(LABELS)
    df["sex_name"] = df["sex"].map({0: "Жінки", 1: "Чоловіки"})
    return ds, df


def save(fig_name):
    os.makedirs(OUT_DIR, exist_ok=True)
    path = os.path.join(OUT_DIR, fig_name)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    return path


def plot_line(df):
    """Лінійний графік: середній холестерин за віковими групами."""
    d = df.copy()
    d["age_group"] = pd.cut(d["age"], bins=[25, 40, 50, 60, 80], labels=["до 40", "41-50", "51-60", "61+"])
    means = d.groupby(["age_group", "status"], observed=True)["chol"].mean().reset_index()
    plt.figure(figsize=(8, 5))
    sns.lineplot(data=means, x="age_group", y="chol", hue="status", style="status",
                 markers=True, dashes=False, palette=PALETTE, linewidth=2.5)
    plt.title("Середній холестерин за віковими групами")
    plt.xlabel("Вікова група")
    plt.ylabel("Холестерин (мг/дл)")
    plt.legend(title="Стан")
    return save("line.png")


def plot_hist(df):
    plt.figure(figsize=(8, 5))
    sns.histplot(df["age"], bins=20, color="#3d6fb6", kde=True)
    plt.title("Розподіл віку пацієнтів")
    plt.xlabel("Вік (роки)")
    plt.ylabel("Кількість пацієнтів")
    return save("histogram.png")


def plot_scatter(df):
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="age", y="thalach", hue="status", palette=PALETTE, alpha=0.8)
    plt.title("Вік і максимальний пульс")
    plt.xlabel("Вік (роки)")
    plt.ylabel("Максимальний пульс (уд/хв)")
    plt.legend(title="Стан")
    return save("scatterplot.png")


def plot_bar(df):
    """Стовпчикова діаграма з групуванням: холестерин за статтю та діагнозом."""
    plt.figure(figsize=(8, 5))
    sns.barplot(data=df, x="sex_name", y="chol", hue="status", palette=PALETTE, errorbar=None)
    plt.title("Середній холестерин за статтю та станом")
    plt.xlabel("Стать")
    plt.ylabel("Холестерин (мг/дл)")
    plt.ylim(0, 330)
    plt.legend(title="Стан")
    return save("barplot.png")


def plot_pie(df):
    counts = df["status"].value_counts()
    plt.figure(figsize=(6, 6))
    plt.pie(counts, labels=counts.index, autopct="%1.1f%%", startangle=90,
            colors=[PALETTE[s] for s in counts.index], wedgeprops={"edgecolor": "white"})
    plt.title("Частка пацієнтів із серцевим захворюванням")
    return save("pie.png")


def plot_heatmap(df):
    cols = ["age", "trestbps", "chol", "thalach", "oldpeak", "disease"]
    plt.figure(figsize=(8, 6))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("Теплова карта кореляцій")
    return save("heatmap.png")


def plot_box(df):
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="status", y="chol", hue="status", palette=PALETTE, legend=False)
    plt.title("Холестерин у здорових і хворих пацієнтів")
    plt.xlabel("Стан")
    plt.ylabel("Холестерин (мг/дл)")
    return save("boxplot.png")


def main():
    ds, df = load_data()
    print("Метадані:")
    print({k: ds.metadata[k] for k in ("name", "num_instances", "num_features", "area")})
    print("\nІнформація про змінні:")
    print(ds.variables[["name", "role", "type"]])
    print("\nПерші 5 рядків:")
    print(df.head())
    print("\nОписова статистика:")
    print(df.describe())
    print("\nПропущені значення:")
    print(df.isna().sum()[lambda s: s > 0])
    for func in (plot_line, plot_hist, plot_scatter, plot_bar, plot_pie, plot_heatmap, plot_box):
        print("Збережено:", os.path.basename(func(df)))
    print("\nСередній холестерин за станом:")
    print(df.groupby("status")["chol"].mean().round(1))
    print("\nКореляція віку з діагнозом:", round(df["age"].corr(df["disease"]), 2))


if __name__ == "__main__":
    main()
