import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
import joblib 

df = pd.read_csv('diamonds.csv')

df['volume'] = df['x'] * df['y'] * df['z']

df_encoded = pd.get_dummies(df, columns=['cut', 'color', 'clarity'], drop_first=True)

features = ['carat', 'depth', 'volume'] + [col for col in df_encoded.columns if col.startswith(('cut_', 'color_', 'clarity_'))]
X = df_encoded[features]
y = df_encoded['price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

numerical_features = ['carat', 'depth', 'volume']
scaler = StandardScaler()
X_train[numerical_features] = scaler.fit_transform(X_train[numerical_features])
X_test[numerical_features] = scaler.transform(X_test[numerical_features])

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

def predict_price(carat, cut, color, clarity, depth, volume):

    input_data = pd.DataFrame({
        'carat': [carat],
        'depth': [depth], 
        'volume': [volume]
    })
    
    for col in X.columns:
        if col.startswith('cut_'):
            input_data[col] = 1 if cut in col else 0
        elif col.startswith('color_'):
            input_data[col] = 1 if color in col else 0
        elif col.startswith('clarity_'):
            input_data[col] = 1 if clarity in col else 0

    input_data[numerical_features] = scaler.transform(input_data[numerical_features])
    
    return model.predict(input_data)[0]

predicted = predict_price(1.52, 'Premium', 'F', 'VS2', 62.2, 7.27*7.33*4.55)
print(f"Predicted: Rs.{predicted:.2f}")


save_data={'model':model , 'scaler': scaler , 'features':X.columns.tolist() }
joblib.dump(save_data,"diamond_price.joblib")
print("Model Saved Successfully")