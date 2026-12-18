#En este archivo creamos la función predict_single que se encarga de realizar la predicción de un pingüino utilizando el modelo entrenado.
#Utilizamos como entrada un diccionario con las características del pingüino, el DictVectorizer, el StandardScaler y el modelo entrenado.
def predict_single(penguin, dv, scaler, model):
    #Transformamos el diccionario de entrada en un array utilizando el DictVectorizer.
    x = dv.transform([penguin])
    #Normalizamos las características numéricas utilizando el StandardScaler.
    numeric_idx = [0, 1, 2, 3]
    #Aplicamos la normalización solo a las características numéricas.
    x[:, numeric_idx] = scaler.transform(x[:, numeric_idx])
    #Y devolvemos la predicción del modelo para el pingüino dado.
    return (model.predict(x)[0])  