import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import pickle

# 1. Load dataset
data = pd.read_csv("data.csv")

# 2. 📊 SHOW GRAPH (Step 4)
plt.scatter(data['Hours'], data['Final_Score'])
plt.xlabel("Study Hours")
plt.ylabel("Final Score")
plt.title("Hours vs Score")
plt.show()

# 3. Prepare data
X = data[['Hours', 'Attendance', 'Previous_Score']]
y = data['Final_Score']

# 4. Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# 5. Train model
model = LinearRegression()
model.fit(X_train, y_train)
from sklearn.metrics import r2_score

y_pred = model.predict(X_test)
print("Accuracy:", r2_score(y_test, y_pred))

# 6. Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model trained and saved!")

# 7. Take input
hours = float(input("Enter study hours: "))
attendance = float(input("Enter attendance (%): "))
previous = float(input("Enter previous score: "))

# 8. Predict
prediction = model.predict([[hours, attendance, previous]])

print(f"Predicted Final Score: {prediction[0]:.2f}")