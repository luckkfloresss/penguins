#En este archivo creamos la aplicación web utilizando Flask, que nos permitirá realizar predicciones de especies de pingüinos a través de una API REST.
import pickle
from flask import Flask, jsonify, request
#Importamos también la función predict_single desde el archivo predict_service.py, que se encargará de realizar la predicción de un pingüino utilizando el modelo entrenado.
from predict_service import predict_single

#Metemos dentro de la variable app la instancia de la clase Flask, que nos permitirá crear la aplicación web, entre paréntesis le pasamos el nombre de la aplicación, en este caso 'predict'.
app = Flask('predict')

#Para poder utilizar diferentes modelos de predicción, creamos un diccionario llamado model_files que contiene los nombres de los modelos como claves y las rutas a los archivos donde se encuentran los modelos entrenados como valores.
model_files = {
    'logistic_regression': 'models/logistic_regression.pck',
    'svm': 'models/svm.pck',
    'knn': 'models/knn.pck',
    'tree': 'models/tree.pck',
}

models = {}
#Con un bucle recorremos el diccionario model_files y cargamos cada modelo entrenado desde su archivo correspondiente utilizando pickle.load(). 
for i in model_files:
    #Leemos el archivo del modelo correspondiente y cargamos los objetos necesarios para realizar la predicción (DictVectorizer, StandardScaler y el modelo).
    with open(model_files[i], 'rb') as f:
        dv, scaler, model = pickle.load(f)
    #Guardamos los objetos cargados en el diccionario models, utilizando el nombre del modelo como clave y una tupla con los objetos como valor.
    models[i] = (dv, scaler, model)

#Definimos la ruta '/predict/<model_name>' que recibirá solicitudes POST, y dentro de la función predict() obtenemos los datos del pingüino enviados en formato JSON, llamamos a la función predict_single() para obtener la especie y devolvemos el resultado en formato JSON otra vez.
@app.route('/predict/<model_name>', methods=['POST'])
def predict(model_name):
    dv, scaler, model = models[model_name]
    penguin = request.get_json()
    species = predict_single(penguin, dv, scaler, model)

    result = {
        'species': species
    }

    return jsonify(result)

#Finalmente, si el archivo se ejecuta directamente, iniciamos la aplicación web en modo debug y en el puerto 8000.
if __name__ == '__main__':
    app.run(debug=True, port=8000)  