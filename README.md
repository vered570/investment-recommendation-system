# AI Investment Recommendation System (GemelNet KGI Robo-Advisor)

End-to-end machine learning system that builds personalized investment portfolios for Israeli KGI funds in real-time.

The system predicts an allocation strategy across risk levels and then dynamically selects the best performing funds from the live market.

---

## Architecture
Offline ML → Predict strategy → Real-time portfolio builder

1. Train CatBoost model on synthetic financial population
2. Predict allocation across 8 risk buckets
3. Select best funds using Sharpe ratio & returns
4. Build final portfolio via Flask API

---

## My Contribution
I designed and implemented the entire pipeline:
- Data ingestion from data.gov.il API
- Feature engineering & synthetic dataset generation (30K users)
- Multi-output regression model (CatBoost)
- Real-time portfolio selection algorithm
- Backend API (Flask) + UI integration

---

## Technologies
Python, Pandas, Scikit-learn, CatBoost, Flask, REST API

---

## Results
- 96.8% correct primary risk bucket classification
- <1% allocation prediction error (MAE)
- Stable performance across 5-fold cross validation

---

## How to Run
```bash
python gemelNetApi.py
python model.py
python app.py
gnshare&utm_medium=link2&utm_source=sharebutton)
