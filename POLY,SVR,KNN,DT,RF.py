import numpy as np
import matplotlib.pyplot as plt
import pandas as pd  

dataset = pd.read_csv(r"C:\Users\komly\Downloads\emp_sal.csv")

x = dataset.iloc[:, 1:2].values
y = dataset.iloc[:, 2].values

from sklearn.linear_model import LinearRegression
lin_reg = LinearRegression()
lin_reg.fit(x,y)

# linear regression visualization 
plt.scatter(x,y, color = 'red')
plt.plot(x, lin_reg.predict(x), color = 'blue')
plt.title('Linear Regression graph')
plt.xlabel('position level')
plt.ylabel('salary')
plt.show()
         
lin_model_pred = lin_reg.predict([[6.5]])
lin_model_pred

# polynomial model

from sklearn.preprocessing import PolynomialFeatures
poly_reg = PolynomialFeatures(degree=2)
x_poly = poly_reg.fit_transform(x)
poly_reg.fit(x_poly,y)

lin_reg_2 = LinearRegression()
lin_reg_2.fit(x_poly,y)

print(lin_reg)# linear regression with 1degree poly
print(poly_reg) #poly with 2degree
print(lin_reg_2) # linear model with 2 degree

plt.scatter(x,y, color = 'red')
plt.plot(x, lin_reg_2.predict(poly_reg.fit_transform(x)), color = 'blue')
plt.title('Truth or Bluff (PolynomialRegression)')
plt.xlabel('Position Level')
plt.ylabel('salary')
plt.show()

# Linear model prediction
lin_model_pred = lin_reg.predict([[6.5]])
lin_model_pred

# poly model prediction
poly_model_pred =  lin_reg_2.predict(poly_reg.fit_transform([[6.5]]))
print(poly_model_pred)

# svr model prediction
from sklearn.svm import SVR
svr_regressor = SVR(kernel = 'poly', degree=4, gamma= 'auto')
svr_regressor.fit(x, y)
 
svr_model_pred = svr_regressor.predict([[6.5]])
print(svr_model_pred)

# knn model
from sklearn.neighbors import KNeighborsRegressor
knn_regressor = KNeighborsRegressor(n_neighbors=2, algorithm= 'brute')
knn_regressor.fit(x,y)

knn_model_pred = knn_regressor.predict([[6.5]])

# TREE ALGORITHM
from sklearn.tree import DecisionTreeRegressor
dt_regressor = DecisionTreeRegressor()
dt_regressor.fit(x,y)

dt_model_pred = dt_regressor.predict([[6.5]])
dt_model_pred

 # RANDM FOREST
from sklearn.ensemble import RandomForestRegressor
rf_reg = RandomForestRegressor(random_state=0, n_estimators=8)
rf_reg.fit(x,y)

rf_model_pred = rf_reg.predict([[6.5]])
print (rf_model_pred)


         

