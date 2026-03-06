import os
import numpy as np
from flask import Flask, render_template, request
from keras.models import load_model
from keras.preprocessing import image
from werkzeug.utils import secure_filename

# Initialize app
app = Flask(__name__)

# Config
UPLOAD_FOLDER = "static/uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

# Load model
MODEL_PATH = "model/final_model_weights.hdf5"
model = load_model(MODEL_PATH)

CLASS_NAMES = ["Organic", "Recyclable"]

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)


def prepare_image(img_path):
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = image.img_to_array(img)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = img_array / 255.0
    return img_array


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    probability = None
    image_path = None

    if request.method == "POST":
        if "file" not in request.files:
            return render_template("index.html")

        file = request.files["file"]

        if file.filename == "":
            return render_template("index.html")

        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(filepath)

        img = prepare_image(filepath)
        result = model.predict(img)[0]

        predicted_class = np.argmax(result)
        prediction = CLASS_NAMES[predicted_class]
        probability = round(float(result[predicted_class]) * 100, 2)
        image_path = filepath

    return render_template(
        "index.html",
        prediction=prediction,
        probability=probability,
        image_path=image_path,
    )

if __name__ == "__main__":
    app.run(debug=False)