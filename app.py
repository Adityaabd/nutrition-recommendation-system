from flask import Flask, render_template, request
import pandas as pd

app = Flask(__name__)

df = pd.read_csv("datasets.csv")   

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    craving = request.form["craving"].lower()

    if craving not in df['craving'].values:
        return render_template("index.html", result="Craving not found in dataset")

    deficiency = df[df['craving']==craving]['nutrient_deficiency'].values[0]
    foods = df[df['nutrient_deficiency']==deficiency]['food_recommendation'].values[0]

    result = f"Deficiency: {deficiency} | Recommended Foods: {foods}"
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
