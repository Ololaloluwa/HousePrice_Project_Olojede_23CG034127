from flask import Flask, render_template, request
import joblib
import pandas as pd
import os

app = Flask(__name__)

# Load the trained model pipeline
model_path = os.path.join('model', 'house_price_model.pkl')
model = joblib.load(model_path)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get data from form
        features = {
            'OverallQual': int(request.form['OverallQual']),
            'GrLivArea': float(request.form['GrLivArea']),
            'TotalBsmtSF': float(request.form['TotalBsmtSF']),
            'GarageCars': int(request.form['GarageCars']),
            'FullBath': int(request.form['FullBath']),
            'YearBuilt': int(request.form['YearBuilt'])
        }
        
        # Create DataFrame for prediction
        input_data = pd.DataFrame([features])
        
        # Make prediction
        prediction = model.predict(input_data)[0]
        
        return render_template('index.html', 
                             prediction_text=f'Estimated House Price: ${prediction:,.2f}',
                             features=features)
                             
    except Exception as e:
        return render_template('index.html', error_text=f'Error: {str(e)}')

if __name__ == '__main__':
    app.run(debug=True)
