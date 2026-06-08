import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestRegressor
import joblib

print("Loading data...")
df = pd.read_csv('Nassau Candy Distributor.csv')

df['Order Date'] = pd.to_datetime(df['Order Date'], format='%d-%m-%Y')
df['Ship Date'] = pd.to_datetime(df['Ship Date'], format='%d-%m-%Y')
df['Lead Time'] = (df['Ship Date'] - df['Order Date']).dt.days

factory_mapping = {
    'Wonka Bar - Nutty Crunch Surprise': "Lot's O' Nuts",
    'Wonka Bar - Fudge Mallows': "Lot's O' Nuts",
    'Wonka Bar -Scrumdiddlyumptious': "Lot's O' Nuts",
    'Wonka Bar - Milk Chocolate': "Wicked Choccy's",
    'Wonka Bar - Triple Dazzle Caramel': "Wicked Choccy's",
    'Wonka Gum': "Sugar Shack",
    'Kazookles': "Sugar Shack",
    'Lickable Wallpaper': "Sugar Shack",
    'Fizzy Lifting Drinks': "Secret Factory",
    'Laffy Taffy': "Secret Factory",
    'SweeTARTS': "Secret Factory",
    'Nerds': "The Other Factory",
    'Hair Toffee': "The Other Factory",
    'Everlasting Gobstopper': "The Other Factory",
    'Fun Dip': "The Other Factory"
}
df['Origin Factory'] = df['Product Name'].map(factory_mapping)

df.to_csv('processed_nassau_data.csv', index=False)

ml_df = df[['Product Name', 'Origin Factory', 'Region', 'Ship Mode', 'Lead Time']].dropna().copy()

label_encoders = {}
for col in ['Product Name', 'Origin Factory', 'Region', 'Ship Mode']:
    le = LabelEncoder()
    ml_df[col] = le.fit_transform(ml_df[col])
    label_encoders[col] = le

X = ml_df.drop('Lead Time', axis=1)
y = ml_df['Lead Time']

print("Training predictive model...")
model = RandomForestRegressor(n_estimators=50, random_state=42)
model.fit(X, y)

joblib.dump(model, 'shipping_model.pkl')
joblib.dump(label_encoders, 'encoders.pkl')
print("✅ Data Prep Complete! Model saved.")