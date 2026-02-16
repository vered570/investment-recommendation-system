# Smart Recommendation System for KGI Funds (GemelNet)

This project is a full End-to-End prototype of an AI-based recommendation system ("Robo-Advisor") specializing in the "קופות גמל להשקעה" (KGI) investment product in Israel.

The system operates on a unique **hybrid architecture**:
1. **Machine Learning Phase (Offline)**: A CatBoostRegressor model is trained offline to analyze user profiles and predict the ideal allocation strategy across 8 predefined risk buckets (risk_buckets).

2. **Real-Time Serving (Online)**: A Flask server operates online, takes the strategy from the trained model, and in real-time, selects the actual, best-performing funds (based on Sharpe ratio and returns) from the entire market to build the portfolio.

---

## 📂 Project Structure

### `gemelNetApi.py`
* Fetches current and historical KGI fund data from the `data.gov.il` API.
* Cleans, filters, and calculates metrics (e.g., volatility, Sharpe ratio, 3-year yield).
* Computes a `fund_risk_score` for each fund and assigns it to one of **8 "risk buckets"**.
* Generates a synthetic dataset of **30,000 users** (`synth_users`) based on an economic model of the Israeli market (e.g., avg. salary ₪13,935, "Savers" profile).
* Creates the training file by matching users to risk-bucket-based portfolios.

**Output Files:**
* `kgi_latest.csv` – Cleaned and up-to-date data of 136 active funds.
* `users_30k.csv` – The 30,000 synthetic user dataset.
* `portfolios_training_realtime.csv` – The training table (user → risk bucket → allocation %).

---

### `model.py`
* Loads user data (X) and portfolio allocations (Y).
* Creates the training matrix (Y) by using a `pivot_table` of the risk buckets, giving each user 8 target columns (one for each bucket).
* Trains a **`CatBoostRegressor`**.
* The loss function is **`MultiRMSE`** – for Multi-Output Regression.
* Performs model evaluation using:
    * MAE (Mean Absolute Error)
    * RMSE (Root Mean Squared Error)
    * Overall Accuracy (Top Bucket)
    * 5-Fold Cross-Validation

**Output Files:**
* `model_realtime.joblib` – The trained AI model.
* `bucket_encoder.joblib` – The dictionary mapping the 8 buckets.
* `model_realtime_metadata.json` – A summary file of performance metrics (MAE, RMSE, Accuracy, etc.).

---

### `app.py`
* A **Flask** server that runs the application.
* Loads the trained model (`model_realtime.joblib`) and the latest fund data (`kgi_latest.csv`).
* Serves the front-end UI (`index.html`) on the root route.
* Exposes an API at the `/predict` endpoint, which accepts user data as JSON.
* Executes the **Hybrid Logic** (`select_best_funds_realtime`):
    1.  Gets a prediction from the AI (an abstract strategy of % for 8 buckets).
    2.  Selects the best real-world fund (by Sharpe & yield) for each required bucket in real-time.
    3.  Rounds and normalizes the final portfolio (`round_allocations`, `merge_small_buckets_to_defensive`).

---

### `index.html` & `script.js`
* The application's front-end UI.
* An HTML form to collect the 9 user parameters.
* JavaScript code (`script.js`) that performs client-side validation (e.g., age > 18), sends a `fetch` request to `/predict`, and displays the results.

---

## 📈 Model Performance (from run results)

The model was trained on 24,000 samples and tested on 6,000 new samples. The results prove genuine learning and high stability:

| Metric | Result | Meaning |
| :--- | :--- | :--- |
| **Overall Accuracy (Top Bucket)** | **96.87%** | The model correctly identified the main risk bucket in the portfolio almost 97% of the time. |
| **Mean Absolute Error (CV MAE)** | **0.77%** | The average error in predicting the allocation % for any bucket is less than 1%. |
| **Consistency (from CV)** | **97.4%** | The model's performance was almost identical across all 5 cross-validation folds. |
| **RMSE (Test Set)** | **3.32%** | The overall root mean squared error is very low. |

### Feature Importance

The model "learned" the correct financial logic:
1.  **Risk Tolerance (`risk_tolerance_1_5`): 63.21%**
2.  **Investment Horizon (`horizon_years`): 31.05%**
3.  **Other Features (Indexed, Sums, etc.):** ~5.7%

---

## ⚙️ Installation & Usage

1.  Clone this repository and install the dependencies:
    ```bash
    pip install pandas numpy requests scikit-learn matplotlib catboost joblib flask
    ```

2.  Ensure you have an active internet connection to fetch data from the GemelNet API.

---

## 🧑‍💻 How to Run

### 1. Create the Datasets
(Run this once, or to update the fund data)
```bash
python gemelNetApi.py 
```


### 2. Train the model 

```bash
python model.py
```

### 3. Run the Application Server

```bash
python app.py
```

### [Marketing video](https://drive.google.com/file/d/1PWUMEP56yE5ttxP9gpwFR9Zz9dmk4vcN/view?usp=drive_web)

### [Presentation](https://www.canva.com/design/DAG4Y-fLPm0/lIccWq847izFSE73x4lD5g/edit?utm_content=DAG4Y-fLPm0&utm_campaign=designshare&utm_medium=link2&utm_source=sharebutton)
