# ====================================================================
# Прізвище, ім'я, по батькові: Гайдай Вікторія Леонідівна
# Група:                       ЗК-33
# Дата виконання:              15.05.2026
# ====================================================================

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sqlalchemy import create_engine
from sqlalchemy.exc import OperationalError

DB_USER = "student"
DB_PASSWORD = "student"
DB_HOST = "localhost"
DB_PORT = 3306
DB_NAME = "meteo"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def section(title: str) -> None:
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def load_observations(retries: int = 12, delay: float = 2.5) -> pd.DataFrame:
    """Підключитися до MySQL і завантажити таблицю observations.

    MySQL-контейнер на старті виконує LOAD DATA INFILE, що займає
    ~20–30 секунд. Тому робимо retry-цикл — перші спроби очікувано
    падають з OperationalError (server not ready).
    """
    url = (
        f"mysql+mysqlconnector://{DB_USER}:{DB_PASSWORD}"
        f"@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(url)
    for attempt in range(1, retries + 1):
        try:
            df = pd.read_sql("SELECT * FROM observations", engine)
            print(f"Підключено до MySQL з {attempt}-ї спроби. Рядків: {len(df)}")
            return df
        except OperationalError:
            if attempt == retries:
                raise
            print(f"  MySQL ще не готова (спроба {attempt}/{retries})...")
            time.sleep(delay)
    raise RuntimeError("Unreachable")


# ====================================================================
# БЛОК 1. NumPy (15 балів)
# ====================================================================

def block_1_numpy(df_raw: pd.DataFrame) -> None:
    section("БЛОК 1. NumPy")

    # Конвертуємо колонки у numpy-масиви для швидкої роботи
    t_raw = df_raw['temperature_c'].values
    rh_raw = df_raw['humidity_pct'].values
    wind_raw = df_raw['wind_speed_ms'].values
    obs_ids = df_raw['obs_id'].values
    dates = df_raw['datetime'].values

    # 1) Побудувати np.array apparent temperature за формулою: T_app = T - (100 - RH) / 5
    apparent = t_raw - (100 - rh_raw) / 5
    print(f"1) T_app: len={len(apparent)}, min={np.nanmin(apparent):.2f}, max={np.nanmax(apparent):.2f}")

    # 2) Замінити викидні значення на np.nan
    temperature_clean = np.where((t_raw > 60) | (t_raw < -60), np.nan, t_raw)
    wind_clean = np.where(wind_raw > 100, np.nan, wind_raw)

    # Рахуємо, скільки викидів знайшли (ігноруючи NaN при порівнянні)
    t_outliers_count = np.sum(~np.isnan(t_raw) & ((t_raw > 60) | (t_raw < -60)))
    w_outliers_count = np.sum(~np.isnan(wind_raw) & (wind_raw > 100))
    print(f"2) Викидів температури замінено: {t_outliers_count}")
    print(f"   Викидів вітру замінено:       {w_outliers_count}")

    # 3) Порахувати mean / median / std температури ВРУЧНУ
    mean_t = np.nanmean(temperature_clean)
    median_t = np.nanmedian(temperature_clean)
    std_t = np.nanstd(temperature_clean)
    print(f"3) mean={mean_t:.3f}  median={median_t:.3f}  std={std_t:.3f}")

    # 4) Маска: скільки спостережень "морозних" (T<0) і "жарких" (T>30)
    n_frost = np.sum(~np.isnan(temperature_clean) & (temperature_clean < 0))
    n_hot = np.sum(~np.isnan(temperature_clean) & (temperature_clean > 30))
    print(f"4) морозних: {n_frost}    жарких: {n_hot}")

    # 5) argmax / argmin температури -> повернути obs_id і datetime
    idx_max = np.nanargmax(temperature_clean)
    idx_min = np.nanargmin(temperature_clean)
    print(f"5) Max T: obs_id={obs_ids[idx_max]} at {dates[idx_max]}")
    print(f"   Min T: obs_id={obs_ids[idx_min]} at {dates[idx_min]}")


# ====================================================================
# БЛОК 2. Pandas — очищення (20 балів)
# ====================================================================

def block_2_cleaning(df_raw: pd.DataFrame) -> pd.DataFrame:
    section("БЛОК 2. Pandas — очищення")

    rows_before = len(df_raw)
    df = df_raw.copy()

    # 1) Перевірте типи (info), статистику (describe).
    print("1) Інформація про типи:")
    df.info()
    print("\nСтатистика до очищення:")
    print(df.describe())

    # 2) Перевести datetime у тип datetime та зробити індексом.
    df['datetime'] = pd.to_datetime(df['datetime'])
    df.set_index('datetime', inplace=True)

    # 3) Видалити повні дублі рядків.
    rows_before_dedup = len(df)
    df.drop_duplicates(inplace=True)
    n_dups = rows_before_dedup - len(df)
    print(f"\n2) drop_duplicates: видалено {n_dups}")

    # 4) Заповнити NaN у humidity_pct медіаною по місяцю в межах міста.
    df['month'] = df.index.month
    nan_humidity_before = df['humidity_pct'].isna().sum()
    df['humidity_pct'] = df.groupby(['city', 'month'])['humidity_pct'].transform(
        lambda s: s.fillna(s.median())
    )
    n_filled = nan_humidity_before - df['humidity_pct'].isna().sum()
    print(f"3) Заповнено NaN humidity_pct: {n_filled}")

    # 5) Прибрати фізичні викиди (фільтрація Dataframe)
    rows_before_outliers = len(df)
    df = df[
        (df['temperature_c'] >= -60) &
        (df['temperature_c'] <= 60) &
        (df['wind_speed_ms'].isna() | ((df['wind_speed_ms'] >= 0) & (df['wind_speed_ms'] <= 60)))
        ]
    n_outliers = rows_before_outliers - len(df)
    print(f"4) Видалено фізичних викидів: {n_outliers}")

    # 6) Звіт очищення.
    print(f"\n   Звіт: {rows_before} → {len(df)} рядків")

    return df


# ====================================================================
# БЛОК 3. Pandas — аналітика (30 балів)
# ====================================================================

def block_3_analytics(df: pd.DataFrame) -> dict:
    section("БЛОК 3. Pandas — аналітика")

    # 1) Середня температура по містах (sort_values).
    by_city_temp = df.groupby('city')['temperature_c'].mean().sort_values()
    print("1) Середня T по містах:")
    print(by_city_temp.round(2).to_string())

    # 2) Сумарні опади по містах. Хто найвологіше?
    by_city_precip = df.groupby('city')['precipitation_mm'].sum().sort_values(ascending=False)
    print("\n2) Сумарні опади по містах:")
    print(by_city_precip.round(1).to_string())

    # 3) Місячна середня температура: resample('ME').mean()
    # Якщо версія Pandas старіша за 2.2, 'ME' може не спрацювати. Універсальніше 'ME' у нових версіях.
    monthly_mean = df['temperature_c'].resample('ME').mean()
    print(f"\n3) Місячна середня T ({len(monthly_mean)} точок):")
    print(monthly_mean.round(2).to_string())

    # 4) Pivot: місто × місяць, значення = середня T.
    pivot = df.pivot_table(values='temperature_c', index='city', columns='month', aggfunc='mean')
    print("\n4) Pivot місто × місяць:")
    print(pivot.round(1).to_string())

    # 5) Кількість днів з опадами > 5 мм по містах.
    # Робимо денні суми по місту та даті, потім фільтруємо > 5 та рахуємо
    daily_sums = df.groupby(['city', df.index.date])['precipitation_mm'].sum()
    rainy_days = daily_sums[daily_sums > 5].groupby(level=0).count().sort_values(ascending=False)
    print("\n5) Дні з опадами > 5 мм:")
    print(rainy_days.to_string())

    # 6) Знайти аномальний місяць.
    # Норма по календарному місяцю (1..12)
    monthly_norm = df.groupby(df.index.month)['temperature_c'].mean()
    # Середня температура конкретного місяця певного року
    ym_mean = df.groupby([df.index.year, df.index.month])['temperature_c'].mean()

    # Рахуємо відхилення
    deviations = {(y, m): val - monthly_norm[m] for (y, m), val in ym_mean.items()}
    anomaly_month = max(deviations, key=lambda k: abs(deviations[k]))
    anomaly_dev = deviations[anomaly_month]

    print(f"\n6) Аномальний місяць: {anomaly_month}  відхилення = {anomaly_dev:+.2f}°C")

    return {
        "by_city_temp": by_city_temp,
        "by_city_precip": by_city_precip,
        "monthly_mean": monthly_mean,
        "pivot": pivot,
    }


# ====================================================================
# БЛОК 4. Matplotlib + інтерпретація (35 балів)
# ====================================================================

def block_4_plots(df: pd.DataFrame, analytics: dict) -> None:
    section("БЛОК 4. Matplotlib")

    # Графік 1: line — місячна динаміка температури по 3 обраних містах.
    fig, ax = plt.subplots(figsize=(11, 5))
    top3_cities = df['city'].unique()[:3]
    for city in top3_cities:
        city_data = df[df['city'] == city]['temperature_c'].resample('ME').mean()
        ax.plot(city_data.index, city_data.values, label=city, marker='o', linewidth=2)

    ax.set_title("Місячна динаміка температури")
    ax.set_xlabel("Дата")
    ax.set_ylabel("Температура (°C)")
    ax.legend(title="Місто")
    ax.grid(True, linestyle='--', alpha=0.7)
    fig.savefig(PLOTS_DIR / "01_monthly_temperature_lines.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 2: bar — сумарні опади по містах.
    fig, ax = plt.subplots(figsize=(8, 5))
    precip_data = analytics['by_city_precip']
    bars = ax.bar(precip_data.index, precip_data.values, color='cornflowerblue', edgecolor='black')

    # Додаємо значення над стовпчиками
    for bar in bars:
        ax.annotate(f'{bar.get_height():.0f}',
                    xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    xytext=(0, 3), textcoords="offset points", ha='center', va='bottom')

    ax.set_title("Сумарні опади по містах за період")
    ax.set_xlabel("Місто")
    ax.set_ylabel("Опади (мм)")
    fig.savefig(PLOTS_DIR / "02_precipitation_by_city.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 3: hist — розподіл температур з вертикальними лініями mean і median.
    fig, ax = plt.subplots(figsize=(9, 5))
    t_clean = df['temperature_c'].dropna()

    ax.hist(t_clean, bins=35, color='mediumseagreen', edgecolor='black', alpha=0.7)
    mean_val, median_val = t_clean.mean(), t_clean.median()

    ax.axvline(mean_val, color='crimson', linestyle='dashed', linewidth=2, label=f'Mean: {mean_val:.1f}°C')
    ax.axvline(median_val, color='navy', linestyle='dotted', linewidth=2, label=f'Median: {median_val:.1f}°C')

    ax.set_title("Розподіл температур")
    ax.set_xlabel("Температура (°C)")
    ax.set_ylabel("Кількість спостережень")
    ax.legend()
    fig.savefig(PLOTS_DIR / "03_temperature_histogram.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Графік 4: heatmap pivot місто × місяць (plt.imshow).
    fig, ax = plt.subplots(figsize=(11, 5))
    pivot = analytics['pivot']
    cax = ax.imshow(pivot.values, cmap='coolwarm', aspect='auto')

    # Додаємо colorbar
    fig.colorbar(cax, label="Температура (°C)")

    # Налаштовуємо осі
    ax.set_xticks(np.arange(len(pivot.columns)))
    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_xticklabels(pivot.columns)
    ax.set_yticklabels(pivot.index)

    ax.set_title("Heatmap: Середня температура (Місто × Місяць)")
    ax.set_xlabel("Місяць")
    ax.set_ylabel("Місто")
    fig.savefig(PLOTS_DIR / "04_city_month_heatmap.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    print(f"4 графіки збережені в {PLOTS_DIR}/")


# ====================================================================

def main() -> None:
    df_raw = load_observations()
    print(f"Завантажено: shape={df_raw.shape}")

    block_1_numpy(df_raw)
    df_clean = block_2_cleaning(df_raw)
    analytics = block_3_analytics(df_clean)
    block_4_plots(df_clean, analytics)


if __name__ == "__main__":
    main()

"""
ВИСНОВКИ (5–8 речень).

Аналізуючи отримані дані, найхолоднішим містом виявилося Дніпро (середня температура 7.44°C), 
тоді як найтеплішим очікувано стала Одеса (11.74°C), 
що зумовлено її приморським розташуванням та м'якшим кліматом. 
Сезонність виражена класичною кривою з літніми піками у червні-липні (понад 20-24°C) 
та зимовим падінням до мінусових значень. 
Розрахунки виявили чітку кліматичну аномалію у вересні 2023 року: 
це була нетипова хвиля різкого похолодання, коли температура впала на 4.15°C нижче багаторічної норми. 
Аналіз опадів показав, що найвологішим містом є Харків (766 мм), а найбільш посушливим — Дніпро. 
На основі цих даних для бізнесу можна надати такі рекомендації: 
1) логістичні склади-холодильники доцільно розміщувати у Дніпрі для максимальної економії енергоресурсів на охолодженні; 
2) при розбудові інфраструктури в Харкові критично важливо закладати в бюджет посилені дренажні 
та водовідвідні системи через велику кількість днів з інтенсивними опадами.
"""
