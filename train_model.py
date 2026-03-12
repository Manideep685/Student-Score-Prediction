import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import LabelEncoder

# Load dataset
data = pd.read_csv("StudentPerformanceFactors.csv")

# -----------------------
# HANDLE MISSING VALUES
# -----------------------

data['Teacher_Quality'].fillna(data['Teacher_Quality'].mode()[0], inplace=True)
data['Parental_Education_Level'].fillna(data['Parental_Education_Level'].mode()[0], inplace=True)
data['Distance_from_Home'].fillna(data['Distance_from_Home'].mode()[0], inplace=True)

# -----------------------
# ENCODE CATEGORICAL DATA
# -----------------------

label_encoder = LabelEncoder()

categorical_columns = [
    'Parental_Involvement',
    'Access_to_Resources',
    'Extracurricular_Activities',
    'Motivation_Level',
    'Internet_Access',
    'Family_Income',
    'Teacher_Quality',
    'School_Type',
    'Peer_Influence',
    'Learning_Disabilities',
    'Parental_Education_Level',
    'Distance_from_Home',
    'Gender'
]

for col in categorical_columns:
    data[col] = label_encoder.fit_transform(data[col])

# -----------------------
# FEATURES AND TARGET
# -----------------------

X = data.drop("Exam_Score", axis=1)
y = data["Exam_Score"]

# -----------------------
# SPLIT DATA
# -----------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------
# TRAIN MODEL
# -----------------------

model = LinearRegression()
model.fit(X_train, y_train)

# -----------------------
# SAVE MODEL
# -----------------------

pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved successfully!")