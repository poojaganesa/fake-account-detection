from flask import Flask, request, render_template
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/predict', methods=['POST'])
def predict():
    followers = int(request.form['followers'])
    following = int(request.form['following'])
    posts = int(request.form['posts'])
    account_age = int(request.form['account_age'])

    data = np.array([[followers, following, posts, account_age]])
    
    result = model.predict(data)[0]

    if result == 1:
        output = "Fake Account Detected ❌"
    else:
        output = "Genuine Account ✅"

    return render_template("result.html", prediction_text=output)

if __name__ == "__main__":
    app.run(debug=True)