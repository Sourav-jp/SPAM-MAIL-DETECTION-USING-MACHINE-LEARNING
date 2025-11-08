from flask import Flask, render_template, request
import pickle
import os

app = Flask(__name__)

# Load model and vectorizer
with open("spam_model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    message = ""
    
    # If user typed a message
    if 'message' in request.form and request.form['message'].strip():
        message = request.form['message']

    # Or if user uploaded a file
    elif 'file' in request.files:
        file = request.files['file']
        if file and file.filename.endswith('.txt'):
            message = file.read().decode('utf-8')
    
    if not message.strip():
        return render_template('index.html', prediction="No input provided!")

    # Predict
    data = vectorizer.transform([message])
    prediction = model.predict(data)[0]

    result = "Spam" if prediction == 1 else "Not Spam"
    return render_template('index.html', prediction=result)


if __name__ == '__main__':
    app.run(debug=True)
