# Food Delivery Prep-Time & ETA Predictor

Predicts food delivery time in minutes from distance, time of day, traffic, weather, vehicle and order volume, and shows where and when deliveries slow down in an interactive dashboard.

**Track:** Data Science | **Tools:** Python, Pandas, NumPy, Plotly, Seaborn, scikit-learn, LightGBM, Streamlit

---

## 1. Project Overview

Food delivery apps often miss their arrival estimates because delivery time depends on many factors at once: how far the customer is, how busy the roads and kitchens are, the weather and the vehicle used. A wrong estimate frustrates customers and increases cancellations.

**Objective:** build a regression model that predicts total delivery duration, together with a peak-hour bottleneck dashboard and an ETA calculator.

**Business questions answered**

1. What is the average delivery time, and which factors increase it the most?
2. How much do rush hours and bad weather add to delivery time?
3. Which vehicle types deliver faster in which traffic conditions?
4. At which hours do bottlenecks occur, and how accurate is the ETA prediction?

---

## 2. Dataset

- **Source:** [Food Delivery Dataset by Gaurav Malik (Kaggle)](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset), file `train.csv`, stored as `data/raw/Zomato Dataset.csv`.
- **Size:** 45,584 delivery orders, 20 columns, from 11 Feb 2022 to 6 Apr 2022.
- **Target:** `Time_taken (min)` (10 to 54 minutes, average 26.3).

| Column | Description |
|---|---|
| `ID`, `Delivery_person_ID` | Order and rider identifiers |
| `Delivery_person_Age`, `Delivery_person_Ratings` | Rider age and rating |
| `Restaurant_latitude`, `Restaurant_longitude` | Restaurant location |
| `Delivery_location_latitude`, `Delivery_location_longitude` | Customer location |
| `Order_Date`, `Time_Orderd`, `Time_Order_picked` | Order date, order time, pickup time |
| `Weather_conditions` | Sunny, Cloudy, Fog, Windy, Stormy, Sandstorms |
| `Road_traffic_density` | Low, Medium, High, Jam |
| `Vehicle_condition`, `Type_of_vehicle` | Vehicle condition (0 to 3) and type (motorcycle, scooter, electric scooter, bicycle) |
| `Type_of_order`, `multiple_deliveries`, `Festival`, `City` | Order type, other deliveries on the same trip, festival flag, city type |
| `Time_taken (min)` | **Target**: total delivery time in minutes |

**Notes on the dataset**

- The project brief names the "Food Delivery Time Prediction" dataset. The smaller dataset with that title has no coordinates or order times, so it could not support the Haversine and cyclical-time steps. This dataset has both.
- There is no "rainy" label. Stormy weather is the closest match.
- There is no order-volume column, so it is estimated as the number of orders in the same date and hour.
- There is no kitchen preparation time. Kitchen load is captured through order volume and multiple deliveries.

---

## 3. Approach

| Step | What was done | Notebook |
|---|---|---|
| 1. Collect | Loaded the raw dataset | `Zomato_Data_Cleaning.ipynb` |
| 2. Clean | Fixed missing values, wrong coordinates, inconsistent text and outliers (see below) | `Zomato_Data_Cleaning.ipynb` |
| 3. Distance | Haversine distance from latitude/longitude | `Zomato_Feature_Engineering.ipynb` |
| 4. Time features | Order hour, day of week, rush-hour flag, cyclical `hour_sin` / `hour_cos`, order volume | `Zomato_Feature_Engineering.ipynb` |
| 5. EDA | Compared delivery time across hour, weather, traffic, vehicle and distance | `EDA_Visualization.ipynb` |
| 6. Model | Linear Regression baseline, then LightGBM Regressor (default and tuned) | `Zomato_Modelling.ipynb` |
| 7. Evaluate | MAE, RMSE, R², error by hour, largest errors, feature importance | `Zomato_Modelling.ipynb` |
| 8. Present | Streamlit dashboard and ETA calculator | `dashboard/app.py` |

### Cleaning steps

- Removed surrounding whitespace in text columns and converted empty strings to missing values.
- Converted numeric columns to numeric types (invalid values became missing).
- Checked for duplicate rows and IDs (none found).
- Standardised `Time_Orderd` to `HH:MM` text and `Order_Date` to `YYYY-MM-DD`.
- Handled missing values in rider age, rating, multiple deliveries and the categorical columns.
- Corrected impossible values (rider ratings above 5, rider ages below 18).
- Coordinates equal to 0 or negative (impossible for Indian cities) were set to missing, so no distance is calculated for those rows.
- Checked delivery-time outliers. The target ranges only from 10 to 54 minutes, so nothing was removed.

### Engineered features

| Feature | Created from | Why it helps |
|---|---|---|
| `distance_km` | Restaurant and delivery coordinates | Straight-line (Haversine) distance between restaurant and customer |
| `order_hour`, `day_of_week` | `Time_Orderd`, `Order_Date` | Time-of-day and weekday patterns |
| `is_rush_hour` | `order_hour` | 1 for lunch (12 to 14) and dinner (19 to 22), otherwise 0 |
| `hour_sin`, `hour_cos` | `order_hour` | Cyclical encoding, so 23:00 and 00:00 are treated as close |
| `order_volume` | Orders in the same date and hour | Busy periods slow kitchens and roads |

### Modelling dataset

`data/cleaned/model_data.csv` has 40,188 rows and 18 columns. Rows with no distance (4,071) or no order hour (1,731) were excluded from it. `ID`, `Delivery_person_ID`, `Time_Order_picked` and the raw coordinates are not used as inputs (`Time_Order_picked` is only known after the restaurant finishes, so it would leak the answer). The data was split 80% train (32,150 rows) and 20% test (8,038 rows) with `random_state=42`. Bicycle deliveries (68 rows) have no order time, so they are excluded from the time-based analysis, the model and the dashboard.

---

## 4. Results

### Model comparison (test set)

| Model | MAE (min) | RMSE (min) | R² |
|---|---|---|---|
| Linear Regression (baseline) | 4.739 | 5.918 | 0.608 |
| LightGBM (default) | 3.019 | 3.735 | 0.844 |
| **LightGBM (tuned, final)** | **3.014** | **3.729** | **0.844** |

- The tuned LightGBM reduces MAE by **36.4%** compared with the baseline and explains about 84% of the variation in delivery time.
- **56.3%** of predictions are within 3 minutes and **82.4%** within 5 minutes of the real delivery time.
- Error is higher in rush hours (MAE 3.23 min) than outside them (2.81 min), and is highest around 12:00 and 19:00 to 21:00.
- Error is higher in Jam and High traffic (3.34 and 3.26 min) than in Low traffic (2.60 min).
- The largest errors are mostly unusually long deliveries (38 to 53 minutes) that the model under-predicts.

### Feature importance (increase in MAE when a feature is shuffled)

Weather (about 2.1 min), traffic density (about 2.0), rider age (about 1.4), distance (about 1.3), rider rating (about 1.2) and vehicle condition (about 1.0) matter most. The time-of-day features show little importance on their own because they overlap with each other and with traffic density.

### Answers to the business questions

1. **Average delivery time and main factors:** the average is **26.3 minutes**. Traffic and weather increase it the most. Jam traffic averages 31.2 min against 21.3 min in low traffic, and Fog and Cloudy weather average 28.9 min against 21.8 min in Sunny weather.
2. **Rush hours and bad weather:** rush hours add about **4.9 minutes** (28.9 vs 24.0). Stormy weather adds about 4 minutes over Sunny (25.9 vs 21.8). The data has no "rainy" label.
3. **Vehicles and traffic:** scooters and electric scooters are fastest (about 24.5 min) and nearly identical. Motorcycles are slowest (27.6 min) at every traffic level. The gap is about 2 minutes in low traffic and about 3 to 4 minutes in medium, high and jam traffic.
4. **Bottlenecks and accuracy:** the slowest period is the evening, around 7 to 9 PM (about 31 min on average), with a smaller peak at lunch. The ETA is off by about 3 minutes on average.

---

## 5. Dashboard and ETA Calculator

Built with Streamlit (`dashboard/app.py`, helper functions in `dashboard/utils.py`).

| Tab | Content |
|---|---|
| Overview | Summary cards (average delivery time, average distance, % late deliveries), bar charts by weather, traffic and vehicle type, vehicle x traffic chart |
| Peak-hour bottlenecks | Heatmap of average delivery time by hour and day of week, average time by hour, rush hour vs other hours |
| Model performance | Model comparison table, actual vs predicted scatter plot, mean absolute error by hour |
| ETA calculator | Enter locations, hour, day, weather, traffic, vehicle and order volume, then see the predicted delivery time in minutes |

- The sidebar filters (weather, traffic, vehicle) change the Overview and bottleneck charts.
- A delivery counts as **late** when it takes longer than 30 minutes (adjustable with the sidebar slider).

**How the ETA calculator works:** it calculates the distance from the entered coordinates (Haversine), builds the time features (`hour_sin`, `hour_cos`, `is_rush_hour`), puts all inputs into one row with exactly the columns the model was trained on (`models/feature_columns.json`), loads the saved model (`models/eta_model.pkl`) and shows the prediction. The model is trained once in the notebook; the dashboard never retrains it.

Screenshots of the dashboard are in the `screenshots/` folder.

---

## 6. Project Structure

```
food-delivery-eta-predictor/
├── .github/
├── dashboard/
│   ├── app.py                         # Streamlit dashboard and ETA calculator
│   └── utils.py                       # Haversine, time features, data preparation
├── data/
│   ├── raw/
│   │   └── Zomato Dataset.csv         # original dataset (not edited)
│   └── cleaned/
│       ├── Zomato_Cleaned.csv         # after cleaning
│       ├── featured_data.csv          # all rows with engineered features
│       └── model_data.csv             # complete rows, model columns only
├── models/
│   ├── eta_model.pkl                  # trained LightGBM pipeline
│   ├── feature_columns.json           # exact model input columns
│   └── metrics.json                   # model comparison metrics
├── notebooks/
│   ├── Zomato_Data_Cleaning.ipynb
│   ├── Zomato_Feature_Engineering.ipynb
│   ├── EDA_Visualization.ipynb
│   └── Zomato_Modelling.ipynb
├── outputs/
│   ├── charts/                        # EDA and model charts (PNG)
│   └── test_predictions.csv           # actual vs predicted on the test set
├── reports/                           # insights report
├── screenshots/                       # dashboard screenshots
├── requirements.txt
├── LICENSE
└── README.md
```

---

## 7. How to Run

**Requirements:** Python 3.11 or newer.

```bash
# 1. Clone the repository
git clone https://github.com/SnehalMali07/food-delivery-eta-predictor.git
cd food-delivery-eta-predictor

# 2. (Optional) create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # Mac / Linux

# 3. Install the libraries
pip install -r requirements.txt

# 4. Launch the dashboard
python -m streamlit run dashboard/app.py
```

The dashboard opens at `http://localhost:8501`.

**To rebuild everything from the raw data**, run the notebooks in `notebooks/` in this order:

1. `Zomato_Data_Cleaning.ipynb`
2. `Zomato_Feature_Engineering.ipynb`
3. `EDA_Visualization.ipynb`
4. `Zomato_Modelling.ipynb` (saves the model and the files the dashboard needs)

---

## 8. Limitations

- Distance is straight-line (Haversine), not road distance.
- The data has no kitchen preparation time and no "rainy" label.
- It covers only about two months (Feb to Apr 2022).
- About 12% of rows were excluded from modelling because of missing coordinates or order time, including all 68 bicycle deliveries.
- The model uses rider age, rating and vehicle condition, which are only known after a rider is assigned.
- Order volume is estimated from the dataset itself, not from the platform's real order counts.

**Future improvements:** road distance from a maps service, real preparation times, more months of data, and online deployment.

---
