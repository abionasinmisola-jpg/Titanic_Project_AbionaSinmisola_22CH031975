from flask import Flask, render_template, request
import joblib
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Load trained model and scaler
model = joblib.load(r'C:\Users\hp\Documents\Titanic_Project_AbionaSinmisola_22CH031975\model\titanic_survival_model.pkl')
scaler = joblib.load(r'C:\Users\hp\Documents\Titanic_Project_AbionaSinmisola_22CH031975\model\scaler.pkl')


@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    # Get data from form
    features = [float(x) for x in request.form.values()]
    # Convert to numpy array
    final_features = np.array(features).reshape(1, -1)
    # Scale the features
    final_features_scaled = scaler.transform(final_features)
    # Make prediction
    prediction = model.predict(final_features_scaled)[0]

    # Map 0/1 to Did Not Survive / Survived
    output = "Survived" if prediction == 1 else "Did Not Survive"

    return render_template('index.html', prediction_text=f'Prediction: {output}')

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
