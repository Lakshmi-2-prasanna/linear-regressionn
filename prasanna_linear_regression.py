import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

#  Create the Dataset
data = {
    'first_hour_likes': [100, 120, 89, 510, 230, 690, 65, 390, 170, 720,
                         800, 705, 40, 980, 560, 75, 320, 480, 290, 630,
                         110, 350, 85, 810, 260, 290, 140, 70, 55, 380],
    
    'total_views': [9000, 12000, 5500, 70000, 45000, 93000, 32000, 280, 10500, 58000,
                    48500, 39000, 3200, 2000, 4600, 4500, 21000, 36000, 4000, 49000,
                    7800, 23500, 5000, 30000, 17000, 46000, 9500, 35000, 3800, 27000]
}

df = pd.DataFrame(data)

# Exploring the Data
print("First 5 rows of data:")
print(df.head())
print("\nBasic statistics:")
print(df.describe())


#Prepare Data for Training
X = df[['first_hour_likes']]  
y = df['total_views']          # Target

#Split into Training and Testing Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#Create and Train the Model
model = LinearRegression()
model.fit(X_train, y_train)

print("\nModel Parameters:")
print(f"Slope (Coefficient): {model.coef_[0]:.2f}")
print(f"Intercept: {model.intercept_:.2f}")

# Prediction on Test Data
y_pred = model.predict(X_test)

print("\nPredictions vs Actual:")
results = pd.DataFrame({'Actual': y_test.values, 'Predicted': y_pred.round()})
print(results)

# Visualize the Regression Line
plt.figure(figsize=(8,5))
plt.scatter(df['first_hour_likes'], df['total_views'], label="Actual Data")
X_line = np.linspace(df['first_hour_likes'].min(),
                     df['first_hour_likes'].max(), 100).reshape(-1,1)
plt.plot(X_line, model.predict(X_line), label="Regression Line")

plt.xlabel('First Hour Likes')
plt.ylabel('Total Views')
plt.title('Linear Regression: Likes vs Views')
plt.legend()
plt.show()


# Answer  for Raj Question
new_likes = 750
predicted_views = model.predict([[new_likes]])
print(f"\nRaj's Question: If I get {new_likes} first-hour likes, how many views?")
print(f"Predicted Total Views: {predicted_views[0]:,.0f}")