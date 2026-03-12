from flask import Flask, render_template, request, redirect, url_for, session
import pickle
import numpy as np
from sklearn.preprocessing import LabelEncoder

app = Flask(__name__)
app.secret_key = "any_random_secret_key"  # required for session

# Load model
model = pickle.load(open("model.pkl", "rb"))

# Dummy label encoders for all categorical columns
categorical_columns = [
    'Parental_Involvement','Access_to_Resources','Extracurricular_Activities',
    'Motivation_Level','Internet_Access','Family_Income','Teacher_Quality',
    'School_Type','Peer_Influence','Learning_Disabilities',
    'Parental_Education_Level','Distance_from_Home','Gender'
]

dummy_labels = {
    'Parental_Involvement':['Low','Medium','High'],
    'Access_to_Resources':['Low','Medium','High'],
    'Extracurricular_Activities':['Low','Medium','High'],
    'Motivation_Level':['Low','Medium','High'],
    'Internet_Access':['No','Yes'],
    'Family_Income':['Low','Medium','High'],
    'Teacher_Quality':['Poor','Average','Good'],
    'School_Type':['Public','Private'],
    'Peer_Influence':['Low','Medium','High'],
    'Learning_Disabilities':['No','Yes'],
    'Parental_Education_Level':['Low','Medium','High'],
    'Distance_from_Home':['Near','Medium','Far'],
    'Gender':['Female','Male']
}

label_encoders = {col: LabelEncoder() for col in categorical_columns}
for col in categorical_columns:
    label_encoders[col].fit(dummy_labels[col])

# -----------------------
# Login Page
# -----------------------
@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        # For simplicity, allow any username/password
        if username and password:
            session['username'] = username
            return redirect(url_for('home'))
        else:
            return render_template('login.html', error="Enter username and password")
    return render_template('login.html')

# -----------------------
# Logout
# -----------------------
@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))

# -----------------------
# Home Page
# -----------------------
@app.route('/')
def home():
    if 'username' not in session:
        return redirect(url_for('login'))
    return render_template("index.html")

# -----------------------
# Prediction
# -----------------------
@app.route('/predict', methods=['POST'])
def predict():
    if 'username' not in session:
        return redirect(url_for('login'))

    try:
        # Numeric fields
        Hours_Studied = float(request.form['Hours_Studied'])
        Attendance = float(request.form['Attendance'])
        Sleep_Hours = float(request.form['Sleep_Hours'])
        Previous_Scores = float(request.form['Previous_Scores'])
        Tutoring_Sessions = float(request.form['Tutoring_Sessions'])
        Physical_Activity = float(request.form['Physical_Activity'])

        # Encode categorical fields
        encoded_values = []
        for col in categorical_columns:
            val = request.form[col]
            encoded_values.append(label_encoders[col].transform([val])[0])

        # Full feature array
        student_features = np.array([[
            Hours_Studied,
            Attendance,
            encoded_values[0],
            encoded_values[1],
            encoded_values[2],
            Sleep_Hours,
            Previous_Scores,
            encoded_values[3],
            encoded_values[4],
            Tutoring_Sessions,
            encoded_values[5],
            encoded_values[6],
            encoded_values[7],
            encoded_values[8],
            Physical_Activity,
            encoded_values[9],
            encoded_values[10],
            encoded_values[11],
            encoded_values[12]
        ]])

        prediction = model.predict(student_features)
        return render_template("index.html", prediction_text=f"Predicted Exam Score: {prediction[0]:.2f}")

    except Exception as e:
        return render_template("index.html", prediction_text=f"Error: {str(e)}")

if __name__ == "__main__":
    app.run(debug=True)