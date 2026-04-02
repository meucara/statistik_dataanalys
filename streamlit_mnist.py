import streamlit as st
from streamlit_drawable_canvas import st_canvas
from PIL import Image
import numpy as np
import cv2
import tensorflow as tf

model = tf.keras.models.load_model('mnist_modell.keras')

st.title("Gissa siffran!")

def preprocess(img_array):
    # Skapar en variabel som slår ihop alla hörn från bildens värden.
    edge_pixels = np.concatenate([img_array[0,:], img_array[-1,:], img_array[:,0], img_array[:,-1]])
    # Tar medelvärdet på hörnen från vår variabel. Om hörnens medelvärde är högre än 127 betyder det att bakgrunden är ljus.
    # Därför kör vi bitwise_not för att inverta om det behövs. 0 är svart och 255 är vit.
    # Funktionen tar 255 - tidigare värde. Så är bakgrund vit så blir det 255 - 255 = 0 vilket blir svart.
    if np.mean(edge_pixels) > 127:
        img_array = cv2.bitwise_not(img_array)
   
    

    # En vanlig pixel på en bakgrund kanske inte är 255 eller 0 därför behövs en till funktion för att samla grupperna av samma pixel
    # och sätta dem till 0 eller 255. funktionen threshhold grupperar pixlarna i grupper och tilldelar här den med lägst pixel 0 o tvärtom.
    _, thresh = cv2.threshold(img_array, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # Jag hade idé att hitta nummret genom att använda pixel värdet 255 vilket borde vara satt efter de första stegen.
    # Tanken var att det däremot kan uppstå problem med handskrivna papper där det kan dyka upp vissa delar som skulle blivit.
    # Vita i min preprocessed bild också och därför räknas in när jag preprocessar nummret. Där av används opencvs findContours.

    # Letar upp största ytan som har sammanhängande pixelvärde 255 för att undvika andra vita små pixlar som kan finnas.
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours: return None
    cnt = max(contours, key=cv2.contourArea)
    # Använder denna funktion för att "rita en rektangel" runt siffran.
    # x är den pixel närmas bildens vänstra hörn.
    # y är pixel närmast toppen.
    # w är bredden och h är höjden
    x, y, w, h = cv2.boundingRect(cnt)

    # När vi har hittat alla pixlar inom rektangeln kan vi fixa till siffran om vi behöver.
    # Med dessa steg så gör vi rektangeln större med tomrum runt siffrans område för att säkerställa att den matchar MNIST set.
    # Jag ökar den med 25 % av rektangelns storlek.
    pad = int(0.25 * max(w, h))
    # Flyttar rektangel åt vänster och uppåt genom att minska värdet (avståndet på x och y).
    # Genom att använda max garanterar jag att värdet inte blir negativt.
    x = max(0, x - pad)
    y = max(0, y - pad)
    
    # Shape ger bredd och höjd. 1 är bredd/ 0 är höjd. Min ser till på samma sätt här att bilden inte ska gå utanför.
    # detta justerar ytan runt höger och nedre del av bild.
    w = min(img_array.shape[1] - x, w + 2 * pad)
    h = min(img_array.shape[0] - y, h + 2 * pad)

    # Använder den svartvita bilden thresh och indexerar de nya värdena på min array.
    total_square = thresh[y:y+h, x:x+w]

    # Ett sätt att förstora siffran ifall den är skriven med för smal penna.
    # Kollar hur mycket av det definierade området är täckt av vita pixlar delar med hela områdets pixlar.
    # Ökar storleken på siffran beroende på hur stor yta som är täckt.
    stroke_density = np.sum(total_square > 0) / (w * h)
    
    if stroke_density < 0.15:
        kernel_size = 40
    elif stroke_density < 0.30:
        kernel_size = 20
    else:
        kernel_size = 0

    if kernel_size > 0:
        # Funktion fron opencv där jag väljer Ellipse som skapar en array utifrån storleken oven (kernel_size)
        # Ellipse för att få rundade hörn som det ser ut i verkligheten.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        # Använder kernel storleken och kör den igenom min total_square för att uttöka siffran.
        # Kernel arrayn som körs igenom är 1or med några nollor i hörn pga ELLIPSE.
        total_square = cv2.dilate(total_square, kernel, iterations=1)

    # För att få en kvadratiskt bild likt MNIST tar jag den länsta sidan av w eller h * w/h.
    side = max(w, h)
    # Skapar en svart (nollor) kvadratisk array med np.zeros
    square = np.zeros((side, side), dtype=np.uint8)
    # Vart siffran ska placeras med hur mycket luft i kvadraten. 
    y_off = (side - h) // 2
    x_off = (side - w) // 2
    # Fyller i den tomma arrayn med nummer arrayn som är i total_square.
    square[y_off:y_off+h, x_off:x_off+w] = total_square

    # Resize med opencvs funktion för att få 20x20.
    array_20 = cv2.resize(square, (20, 20), interpolation=cv2.INTER_AREA)
    # Ritar upp en ny svart array som är 28x28
    final_img = np.zeros((28, 28), dtype=np.uint8)
    # Sätter in min 20x20 array med min siffra centrerat i min 28x28 array.
    final_img[4:24, 4:24] = array_20

    # Försöker centrera siffran bättre genom att att använda indices funktion för att plocka fram rad och kolumnnummer.
    yy, xx = np.indices(final_img.shape)
    # Gör om pixelvärdena till float där 0 är ju svart och 255 vit.
    mass = final_img.astype(np.float32)
    # Räknar ut en totalla summan av de vita pixlarna.
    total_mass = mass.sum()
    if total_mass > 0:
        # Räknar ut den centrerade höjden och bredden. cy som höjd tar rad nummren gånger värdet (massan) i raden och summerar dessa
        # Dekar sen med den totala massan som ger ett värde. Om siffran till exempel är långt ner till höger kommer värdena vara höga
        # eftersom de har högt rad och kolumnnummer. Då kan vi tänka oss att cy kanske blir 18 vilket hade sagt att siffran ska flyttas
        # 4 steg uppåt.
        cy = (yy * mass).sum() / total_mass
        cx = (xx * mass).sum() / total_mass
        move_y = int(round(14 - cy))
        move_x = int(round(14 - cx))

        # Funktionen som flyttar raderna baserat på cy och cx.
        final_img = np.roll(final_img, shift=move_y, axis=0)
        final_img = np.roll(final_img, shift=move_x, axis=1)


    return final_img.astype(np.float64)

def predict(final_img):
    # Gör om färgskalan till 0 och 1 för min CNN modell och reshapar om den utefter CNN kriterier där jag säger
    # 1 en bild, 28X28, färgskala 1 (svart/vit)
    img_input = (final_img / 255.0).reshape(1, 28, 28, 1).astype(np.float32)
    
    # Tar fram pred (max värde) och de 3 sannolikaste prob genom att vända på lista med ::-1 och sen ta index 0,1,2.
    probas = model.predict(img_input)[0]
    pred = np.argmax(probas)
    top3 = np.argsort(probas)[::-1][:3]

    st.success(f'Modellen gissar på {pred}')
    st.write('Topp-3:')
    for i in top3:
        st.write(f'{i}: {probas[i]*100:.1f}%')
        st.progress(float(probas[i]))

# ── Layout ──
tab1, tab2 = st.tabs(["✏️ Rita", "📁 Ladda upp"])

with tab1:
    st.text("Rita en siffra mellan 0-9 för att få en prediktion på vilken det är, försök utmana modellen!")
    canvas_result = st_canvas(
        fill_color='rgba(0, 0, 0, 0)',
        stroke_width=15,
        stroke_color='#FFFFFF',
        background_color='#000000',
        height=280,
        width=280,
        drawing_mode='freedraw',
        key='canvas'
    )

    if canvas_result.image_data is not None:
        img_rgba = canvas_result.image_data.astype('uint8')
        u_input = np.array(Image.fromarray(img_rgba, mode='RGBA').convert('L'), dtype=np.uint8)
        final_img = preprocess(u_input)

        if final_img is not None and final_img.max() > 10:
            predict(final_img)

with tab2:
    uploaded_file = st.file_uploader('Ladda upp en bild på en siffra från 0-9 för att få en prediktion', type=['png', 'jpg', 'jpeg', 'avif'])

    if uploaded_file is not None:
        img = Image.open(uploaded_file).convert('L')
        img_array = np.array(img, dtype=np.uint8)
        final_img = preprocess(img_array)
        st.image(uploaded_file, width=280)
    

        if final_img is not None:
            st.write("Detta är vad modellen ser:")
       
            st.image(final_img / 255.0, width=140)
            predict(final_img)