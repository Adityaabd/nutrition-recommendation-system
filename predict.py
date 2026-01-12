import joblib
import pandas as pd

model = joblib.load("best_model.pkl")
le = joblib.load("label_encoder.pkl")
df = pd.read_csv("datasets.csv")

def recommend_food(craving):
    craving = craving.lower()
    
    if craving not in df['craving'].values:
        return "Craving not found in dataset."

    encoded = le.transform([df[df['craving']==craving]['nutrient_deficiency'].values[0]])
    pred = model.predict([[encoded[0]]])
    deficiency = le.inverse_transform(pred)[0]

    foods = df[df['nutrient_deficiency']==deficiency]['food_recommendation'].values[0]
    return f"Deficiency: {deficiency}\nRecommended Foods: {foods}"

print("\n--- Nutrition Recommendation System ---")
craving = input("Enter your craving: ")
print(recommend_food(craving))
