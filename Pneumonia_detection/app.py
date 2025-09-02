from flask import Flask, render_template, request, redirect, url_for
import os
from model import predict_pneumonia

app = Flask(__name__)

UPLOAD_FOLDER = "uploads/"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


@app.route("/")
def index():
    return render_template("index.html")

# Upload and Predict
@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file part"
    
    file = request.files["file"]
    if file.filename == "":
        return "No selected file"
    
    file_path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(file_path)


    result = predict_pneumonia(file_path)
    
    return render_template("index.html", result=result)

if __name__ == "__main__":
    app.run(debug=True)
