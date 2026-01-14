#import libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
import matplotlib.pyplot as plt
from imblearn.over_sampling import SMOTE


#data collection
df=pd.read_csv("Heart Attack.csv")
print("--------full data---------\n",df)

#data analysis
print("--------first five rows----------\n",df.head())
print("--------last five rows----------\n",df.tail())
print("---------missing values---------\n",df.isnull().sum())

#split data into featuere and target variable
X=df.drop(["class"],axis=1)
print("---------features--------\n",X)
y=df["class"]
print("---------target variable-------\n",y)

#graph of values of class
count_class = y.value_counts() # Count the occurrences of each class
print("-------each class 's count--------\n",count_class)
plt.bar(count_class.index, count_class.values)
plt.xlabel('Class')
plt.ylabel('Count')
plt.title('Class Distribution')
plt.xticks(count_class.index, ['Class 0', 'Class 1'])
plt.show()

#use smote technique for data balance
smote=SMOTE(sampling_strategy='minority',random_state=42) 
x,y=smote.fit_resample(X,y)
print("--------after smote tecnique--------\n",y.value_counts())

#after smote tecnhique
count_class_sm = y.value_counts() # Count the occurrences of each class
print("-------each class 's count--------\n",count_class)
plt.bar(count_class_sm.index, count_class_sm.values)
plt.xlabel('Class')
plt.ylabel('Count')
plt.title('Class Distribution')
plt.xticks(count_class_sm.index, ['Class 0', 'Class 1'])
plt.show()

#split data into traing and testing data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=  42,shuffle=True,stratify=y)
print("-------shape of x train-------\n",x_train.shape)
print("-------shape of x test-------\n",x_test.shape)
print("-------shape of y train-------\n",y_train.shape)
print("-------shape of y test-------\n",y_test.shape)

#train the model using ml algorithms
lr=LogisticRegression()
lr.fit(x_train,y_train)

#predict the values
y_predict=lr.predict(x_test)
print("-------prediction of y-------\n",y_predict)

#accuracy
accuracy=accuracy_score(y_test,y_predict)
print("----------accuracy of logistic regression------\n",accuracy*100,"%")

