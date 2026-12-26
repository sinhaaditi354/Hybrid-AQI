# app.py
from flask import Flask, request, render_template_string, jsonify
from model import load_and_predict
from tensorflow.keras.models import load_model
import joblib
import os
from fuzzy import tri_mf

app = Flask(__name__)

HTML = """
<!doctype html>
<html>
<head>
<title>Hybrid Fuzzy-NN AQI Predictor</title>
<style>
  body { font-family: Arial, sans-serif; background: #f4f4f4; text-align:center; padding-top:40px; }
  form { display:inline-block; background:white; padding:20px; border-radius:10px; box-shadow:0 0 10px rgba(0,0,0,0.1); }
  input { margin:5px; }
  h2 { color:#333; }
</style>
</head>
<body>
  <h2>Hybrid Fuzzy-NN AQI Predictor</h2>
  <form action="/predict" method="post">
    <label>pm25:</label><input name="pm25" value="50"><br>
    <label>pm10:</label><input name="pm10" value="80"><br>
    <label>no2:</label><input name="no2" value="40"><br>
    <label>co:</label><input name="co" value="1.2"><br>
    <label>temp:</label><input name="temp" value="26"><br>
    <label>humidity:</label><input name="humidity" value="60"><br>
    <label>hour:</label><input name="hour" value="14"><br>
    <label>dayofweek:</label><input name="dayofweek" value="2"><br><br>
    <input type="submit" value="Predict">
  </form>
</body>
</html>
"""

@app.route("/")
def index():
    return render_template_string(HTML)


@app.route("/predict", methods=["POST"])
def predict():
    try:
        req = request.form
        sample = {
            "pm25": float(req.get("pm25", 10)),
            "pm10": float(req.get("pm10", 20)),
            "no2": float(req.get("no2", 10)),
            "co": float(req.get("co", 0.5)),
            "temp": float(req.get("temp", 25)),
            "humidity": float(req.get("humidity", 50)),
            "hour": int(req.get("hour", 0)),
            "dayofweek": int(req.get("dayofweek", 0)),
            "pm25_lag1": float(req.get("pm25", 10)),
            "pm25_lag3": float(req.get("pm25", 10)),
            "pm25_lag6": float(req.get("pm25", 10)),
            "pm10_lag1": float(req.get("pm10", 20)),
            "pm10_lag3": float(req.get("pm10", 20)),
            "pm10_lag6": float(req.get("pm10", 20)),
        }

        # Run prediction safely
        pred = load_and_predict(sample)

        # Apply fuzzy logic classification
        aqi = pred
        deg_good = float(tri_mf([aqi], 0, 50, 100)[0])
        deg_moderate = float(tri_mf([aqi], 50, 100, 200)[0])
        deg_poor = float(tri_mf([aqi], 100, 200, 500)[0])

        # Determine qualitative label
        if aqi < 50:
            category = "Good"
            color = "green"
        elif aqi < 100:
            category = "Moderate"
            color = "orange"
        else:
            category = "Poor"
            color = "red"

        result_html = f"""
        <h2>Predicted AQI: <span style='color:{color}'>{aqi:.2f}</span></h2>
        <h3>Air Quality: {category}</h3>
        <p><b>Fuzzy Memberships:</b></p>
        <ul style='list-style:none'>
          <li>Good: {deg_good:.3f}</li>
          <li>Moderate: {deg_moderate:.3f}</li>
          <li>Poor: {deg_poor:.3f}</li>
        </ul>
        <a href="/">← Predict Again</a>
        """
        return result_html

    except Exception as e:
        # Catch model format error (Keras .h5 fix)
        err = str(e)
        if "Could not deserialize" in err:
            return jsonify({
                "error": "Model format error. Please convert your model to .keras format.",
                "fix": "Run: from tensorflow.keras.models import load_model, save_model; "
                       "m=load_model('models/aqi_model.h5', compile=False); save_model(m,'models/aqi_model.keras')"
            }), 500
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5001)
