# statistik_dataanalys
En repository för inlämning av kunskapskontroll till kursen statistik &amp; dataanalys

**kunskapskontroll_2.ipynb** innehåller alla koduppgifter exkluderat:

**app.py** = en liten streamlit sida som hämtar in linjär ml modell för att prediktera bilpriser.

**streamlit_mnist.py** = här existerar den största delen av min kod för sista uppgiften för att klassificera MNIST.
i denna py fil hämtas CNN modellen som är skapad med hjälp av tensorflow/keras som kan ses i kunskapskontroll_2.ipynb.

för att köra streamlit filerna skriv i terminal "streamlit run app.py"/"streamlit run streamlit_mnist".
du behöver även ha modellerna samt model_columns för att köra dem.

har du problem med bibliotek kör pip install -r requirements.txt
