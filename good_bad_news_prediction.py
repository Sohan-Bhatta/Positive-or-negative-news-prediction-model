import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression 
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report 
from sklearn.model_selection import train_test_split 
from sklearn.feature_extraction.text import TfidfVectorizer 


# Reading the dataset 
df = pd.read_csv("all-data.csv", encoding="latin1",header=None)
print(df.head()) 

df.rename(columns={0:"type", 1:"news"}, inplace=True) 
print(df.isnull().sum()) 
print(df.shape) 
print(df.info()) 

from sklearn.preprocessing import LabelEncoder 

le = LabelEncoder() 

df["type_encoded"] = le.fit_transform(df["type"]) 
df.drop(columns="type", inplace=True) 

print(df.info()) 

# spliting the data into X and y to split it further into train and test
X = df["news"] 
y = df["type_encoded"] 

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2 ,random_state=3) 
print(X_train) 
print(y_train) 
print(X_test) 
print(y_test) 

# Converting the text into numbers

feature_extraction = TfidfVectorizer(min_df=1, stop_words="english", lowercase=True, ngram_range=(1,2), max_features=10000) 

X_train_feature = feature_extraction.fit_transform(X_train) 
X_test_feature = feature_extraction.transform(X_test) 

# Creating the model
model = LogisticRegression(class_weight="balanced") 

# train the model by fitting the data into model
model.fit(X_train_feature, y_train) 

# For the accuracy and performance checking

X_train_prediction = model.predict(X_train_feature) 
X_test_prediction = model.predict(X_test_feature) 

acc_train = accuracy_score(y_train, X_train_prediction) 
print(f"Accuracy for training data is : {acc_train}") 

acc_test = accuracy_score(y_test, X_test_prediction) 

print(f"Accuracy for testing data is : {acc_test}") 
print("Classification Report:") 
print(classification_report(y_test, X_test_prediction)) 
print("Confusion Matrix:") 
print(confusion_matrix(y_test, X_test_prediction)) 

# For the new Prediction

def new_prediction_value():
    new_value_for_prediction =  input("Enter the news : ")

    new_prediction_feature = feature_extraction.transform([new_value_for_prediction])
    new_prediction = model.predict(new_prediction_feature)[0]
    if new_prediction == 1:
        print("The news is neutral")
    elif new_prediction == 0:
        print("The news is negative")
    elif new_prediction == 2:
        print("The news is positive")
    else:
        print("News is not valid")

new_prediction_value()