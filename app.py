"""Launch with: python -m streamlit run app.py"""
from pathlib import Path
import json
import pandas as pd
import joblib
import streamlit as st
from preprocessing import prepare_features

BASE = Path(__file__).resolve().parent
st.set_page_config(page_title='Used Car Price Predictor')
st.title('Used Car Price Predictor')
st.write('An educational estimate from used car characteristics.')
st.caption('Prices use dataset dollars ($); the currency code is unverified. Estimates are not guaranteed selling prices.')
if not (BASE / 'models' / 'best_model.joblib').exists():
    st.error('Run train_model.py before launching the application.'); st.stop()
@st.cache_resource
def load_model():
    return joblib.load(BASE / 'models' / 'best_model.joblib')


model = load_model()
metadata = json.loads((BASE / 'models' / 'metadata.json').read_text(encoding='utf-8'))
labels = {'brand': 'Brand', 'model': 'Model', 'fuel_type': 'Fuel type', 'engine': 'Engine',
          'transmission': 'Transmission', 'ext_col': 'Exterior colour',
          'int_col': 'Interior colour', 'accident': 'Accident history', 'clean_title': 'Clean title'}
with st.form('car'):
    left, right = st.columns(2)
    with left:
        year = st.number_input('Model year', min_value=metadata['min_year'], max_value=metadata['max_year'],
                               value=metadata['example_year'], step=1, key='model_year')
    with right:
        mileage = st.number_input('Mileage (miles)', value=metadata['example_mileage'], step=1000.0, key='milage')
    inputs = {'model_year': year, 'milage': mileage}
    for i, column in enumerate(metadata['categorical']):
        with (left if i % 2 == 0 else right):
            options = metadata['options'][column]
            inputs[column] = st.selectbox(labels[column], options,
                index=options.index(metadata['example'][column]), key=column)
    predict = st.form_submit_button('Predict Price')
if predict:
    if mileage < 0:
        st.error('Mileage must be zero or greater.')
    else:
        X = prepare_features(pd.DataFrame([inputs]))
        y_pred = model.predict(X)[0]
        st.success(f'Estimated price: ${y_pred:,.2f} (dataset dollars)')
