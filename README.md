# Smarter Bank Outreach

Machine learning graduation project: which clients should a bank call first about a term deposit?

## The app
- Check one client before calling and see why (SHAP)
- Compare campaign strategies within your budget
- Explore customer segments and model reliability
- Upload a list and get it ranked, with expected profit for your own call cost and subscriber value

![App screenshot](images/app.png)

Choose EGP, USD, EUR, SAR or AED at the top. Exchange rates are editable; the model works in euros internally.

![Why this client](images/why.png)
![Gains chart](images/gains.png)
![Calibration](images/calibration.png)

## What is inside
- `bank_marketing.ipynb`: EDA, preprocessing, model comparison, tuning, evaluation and K-Means segments
- `app.py`: Streamlit app
- `make_charts.py`: charts and the example client file
- `explain.py`: SHAP explanation
- `segments.joblib`: trained K-Means
- `features.py`: feature steps shared by the notebook and the app
- `model.joblib`: trained pipeline and threshold
- `data/bank-full.csv`: UCI Bank Marketing, full older version (45,211 rows, 16 inputs)

## Run it
Python 3.12. On Windows, double-click `run.bat`; or run the commands below.
```bash
pip install -r requirements.txt
streamlit run app.py
```
To retrain: `pip install -r requirements-dev.txt`, then run all notebook cells.

## Results (test set)
| Metric | Value |
|---|---|
| ROC-AUC | 0.80 |
| PR-AUC | 0.45 |
| Recall | 0.67 |
| Precision | 0.31 |

Calling the top 20% of clients reaches about 62% of subscribers.

`duration` is not used because it is only known after the call.

## Limitations
The data is old and has no client ID. Performance dropped on the most recent records (ROC-AUC 0.68), so the model needs checking before any real use.

## Source
[UCI Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing), Moro, Rita and Cortez (2014), CC BY 4.0.

## Author
**Ibrahim Zakaria Rayan**, Data Science student

[Email](mailto:iprahimrayan553@gmail.com) · [GitHub](https://github.com/Ibrhim34) · [LinkedIn](https://www.linkedin.com/in/ibrahim-zakaria-92a761315)

© 2026 Ibrahim Zakaria Rayan. See [LICENSE](LICENSE).
