import pickle

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression


#create a dataframe
df=pd.read_csv('house_price_data.csv')

#Extract X and y
X=df[['size_sqft','no_of_bedrooms','no_of_bathrooms','age_of_house_years','distance_to_city_centre_miles']]
y=df['price_lakhs']

#Create a Model
model=LinearRegression()

#Train the model
model.fit(X,y)

#Make a Predictions
y_pred=model.predict([[900,2,2,9,8]])
print('House Price Is:',y_pred[0])


# Save the Pickle file
with open('lr_model.pkl', 'wb') as f:
    pickle.dump(model, f)
