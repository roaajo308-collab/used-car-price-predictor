"""Fixed cleaning shared by training and the app. No statistics are learned here."""
import numpy as np
import pandas as pd

REFERENCE_YEAR = 2024
NUMERICAL = ['car_age', 'milage']
CATEGORICAL = ['brand', 'model', 'fuel_type', 'engine', 'transmission',
               'ext_col', 'int_col', 'accident', 'clean_title']
REDUCED = ['brand', 'fuel_type', 'engine', 'transmission', 'accident', 'clean_title']


def prepare_features(data):
    data = data.copy()
    year = pd.to_numeric(data['model_year'], errors='coerce')
    year = year.where(year.between(1886, REFERENCE_YEAR) & (year % 1 == 0))
    data['car_age'] = REFERENCE_YEAR - year
    mileage = data['milage'].astype(str).str.replace(',', '', regex=False)
    mileage = mileage.str.replace(' mi.', '', regex=False).str.strip()
    data['milage'] = pd.to_numeric(mileage, errors='coerce')
    data['milage'] = data['milage'].where(np.isfinite(data['milage']) & (data['milage'] >= 0))
    for column in CATEGORICAL:
        if column not in data:
            data[column] = np.nan  # A reduced model does not need these inputs.
        data[column] = data[column].astype('string').str.strip()
        data[column] = data[column].replace({'': pd.NA, '–': pd.NA, '-': pd.NA, '—': pd.NA})
        data[column] = data[column].astype(object).where(data[column].notna(), np.nan)
    return data[NUMERICAL + CATEGORICAL]
