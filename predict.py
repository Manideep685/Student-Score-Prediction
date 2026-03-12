import pickle
import numpy as np

# Load trained model
model = pickle.load(open("model.pkl", "rb"))

# Example student data
# Order must match the dataset columns (except Exam_Score)

student_data = np.array([[
    5,   # Hours_Studied
    90,  # Attendance
    2,   # Parental_Involvement
    1,   # Access_to_Resources
    1,   # Extracurricular_Activities
    7,   # Sleep_Hours
    75,  # Previous_Scores
    2,   # Motivation_Level
    1,   # Internet_Access
    3,   # Tutoring_Sessions
    1,   # Family_Income
    2,   # Teacher_Quality
    0,   # School_Type
    1,   # Peer_Influence
    3,   # Physical_Activity
    0,   # Learning_Disabilities
    2,   # Parental_Education_Level
    1,   # Distance_from_Home
    1    # Gender
]])

# Predict score
prediction = model.predict(student_data)

print("Predicted Exam Score:", prediction[0])