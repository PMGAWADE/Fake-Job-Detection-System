from flask import Flask, request, render_template
import pandas as pd
import joblib

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("fake_job_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    job_desc = request.form["description"]

    # Transform and predict
    vec_desc = vectorizer.transform([job_desc])
    prediction = model.predict(vec_desc)[0]

    result = "🟢 Legitimate Job" if prediction == 0 else "🔴 Fake Job"
    return render_template("index.html", prediction=result)
    
@app.route('/recommendations')
def recommendations():
    # Load your job postings dataset
    df = pd.read_csv("fake_job_postings.csv")

    # Clean up data (just to avoid errors)
    df = df.dropna(subset=['title', 'description']).head(100)

    # Combine title and description for prediction
    texts = df['title'] + " " + df['description']
    X = vectorizer.transform(texts)

    # Predict using your model (0 = real, 1 = fake)
    df['prediction'] = model.predict(X)

    # Filter real jobs only
    real_jobs = df[df['prediction'] == 0].head(10)

    # Convert to a list of dictionaries to pass to the template
    job_list = real_jobs[['title', 'company_profile', 'location', 'description']].fillna("N/A").to_dict(orient='records')

    return render_template('recommendations.html', jobs=job_list)

if __name__ == "__main__":
    app.run(debug=True)
