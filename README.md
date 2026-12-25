# NovaTel Retention Assistant
1. Install Python 3.10+ and run `pip install -r requirements.txt`
2. Start the app: `streamlit run app.py` (opens in your browser)
3. Rebuild the model: `python train.py`
4. Tests: `python -m unittest -v tests.test_app`

`churn/` shared logic and saved model; `notebooks/` analysis with outputs; `data/` dataset and unseen sample.
If the saved model fails to load on your library version, run `python train.py` first.

Data: IBM Telco Customer Churn (github.com/IBM/telco-customer-churn-on-icp4d).
