from flask import Flask, request, jsonify, render_template
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/model.pkl")

@app.route("/")
def home():
    return render_template("fronted.html")

@app.route("/predict", methods=["POST"])
def predict():
    
        data = request.json

        features = np.array([[ 
            float(data["age"]),
            float(data["gender"]),
            float(data["impluse"]),
            float(data["pressurehight"]),
            float(data["pressurelow"]),
            float(data["glucose"]),
            float(data["kcm"]),
            float(data["troponin"])
        ]])

        pred = model.predict(features)[0]
        print("Model raw prediction:", pred)


        if pred=='negative':
            result='negative'
        elif pred=='positive':
            result='positive'


        return jsonify({"prediction":result })

    


if __name__ == "__main__":
    app.run(debug=True)
