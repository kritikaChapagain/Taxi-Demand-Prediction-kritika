from flask import Flask, render_template, request
import pandas as pd
import pickle

# Load saved model, scaler, and poly features
with open("C:/Users/ACER/Desktop/taxi-demand-prediction-system/model/ridge_taxi_model.pkl", "rb") as f:
    model_data = pickle.load(f)

model = model_data['model']
scaler = model_data['scaler']
poly = model_data['poly']

app = Flask(__name__)

# Mapping dictionaries
day_map = {'Sunday':1,'Monday':2,'Tuesday':3,'Wednesday':4,'Thursday':5,'Friday':6,'Saturday':7}
holiday_map = {'No':0,'Yes':1}
weather_map = {'Clear':1,'Cloudy':2,'Drizzle':3,'Foggy':4,'Rainy':5}
event_map = {'No':0,'Religious Event':1,'New Year Parade':2,'Concert':3,'Public Festival':4}
location_map = {
    'Jawalakhel':1,'Koteshwor':2,'Bhaktapur':3,'Baneshwor':4,'New Road':5,
    'Kalanki':6,'Thamel':7,'Pulchowk':8,'Pashupatinath':9,'Durbar Marg':10
}

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    message = ""

    if request.method == 'POST':
        try:
            # Collect form data
            input_df = pd.DataFrame({
                'hour_of_day': [int(request.form['hour_of_day'])],
                'day_of_week_num': [day_map[request.form['day_of_week']]],
                'holiday_num': [holiday_map[request.form['is_holiday']]],
                'temperature': [float(request.form['temperature'])],
                'rainfall': [float(request.form['rainfall'])],
                'weather_condition_num': [weather_map[request.form['weather_condition']]],
                'special_event_num': [event_map[request.form['special_event']]],
                'location_num': [location_map[request.form['location']]]
            })

            # Transform input
            X_poly = poly.transform(input_df)
            X_scaled = scaler.transform(X_poly)
            prediction = model.predict(X_scaled)[0]

            # Handle negative predictions
            if prediction < 0:
                prediction = 0
                message = "Predicted demand: 0 (Negative value adjusted to zero)"
            else:
                message = f"Predicted demand: {round(prediction)}"

        except Exception as e:
            print("Error during prediction:", e)
            message = "Prediction error occurred. Please check your input."

    return render_template('index.html', prediction=prediction, message=message)

if __name__ == "__main__":
    app.run(debug=True)
