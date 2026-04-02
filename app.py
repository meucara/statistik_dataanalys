import streamlit as st
import pandas as pd
import joblib

# Cachar datan så den inte behöver laddas in varje gång
@st.cache_data 
def load_data():
    return pd.read_csv("car_price_dataset.csv", sep=";")

df = load_data()

# Hämtar dels min modell och sparad lista av kolumner för att kunna skapa en DF här där man fyller i rätt info.
model = joblib.load("linear_mod_cars.pk1")
model_columns = joblib.load("model_columns.pkl")

st.title("Välkommen till Linus bilvärdering!")

# --------------------------------- Det som kunden ska kunna fylla i på sidan-----------------------------------------
brand_list = sorted(df['Brand'].unique())
brand = st.selectbox("Märke", brand_list)

model_list = sorted(df[df['Brand'] == brand]['Model'].unique())
model_val = st.selectbox("Modell", model_list)

fuel_list = sorted(df["Fuel_Type"].unique())
fuel = st.selectbox("Välj typ av drivkraft", fuel_list)

transmission_list = sorted(df["Transmission"].unique())
transmission = st.selectbox("Välj typ av växellåda", transmission_list)

year = st.slider("Årsmodell", 2000, 2026, 2015)
engine = st.number_input("Motorstorlek (L)", 1.0, 6.0, 2.0)
doors = st.slider("Antal dörrar", 1, 3, 5)
owner = st.slider("Antal föregående ägare", 1, 10)
milage = st.number_input("Antal km")
#-----------------------------------------------------------------------------------------------------------------

# Hanterar ifyllnad av DF där modellen får ta infon från raden.
if st.button("Beräkna pris"):

    input_df = pd.DataFrame(columns=model_columns)
    # Sätter 0 som värde först på alla columner
    input_df.loc[0] = 0 
    
    # Fyller i från inputen ovan
    input_df['Year'] = year
    input_df['Engine_Size'] = engine
    input_df["Doors"] = doors
    input_df["Owner_Count"] = owner
    input_df["Mileage"] = milage
    
    # Special hantering av de som är dummy kolumner. Fyller i en 1 på rätt kolumn utifrån kunds val.
    if f"Brand_{brand}" in model_columns:
        input_df[f"Brand_{brand}"] = 1
    if f"Model_{model_val}" in model_columns:
        input_df[f"Model_{model_val}"] = 1
    if f"Fuel_Type_{fuel}" in model_columns:
        input_df[f"Fuel_Type_{fuel}"] = 1
    if f"Transmission_{transmission}" in model_columns:
        input_df[f"Transmission_{transmission}"] = 1
    
    # Kallar på modell och sätter in den nyskapade DF 
    prediction = model.predict(input_df)
    
    st.success(f"Det beräknade priset är: {prediction[0]} kronor")