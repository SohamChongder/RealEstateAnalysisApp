import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

def predict_rent(dataset_path='./ML_layer/House_Rent_Dataset.csv', df_test=pd.read_csv('./user_context.csv')):
        df=pd.read_csv(dataset_path)
        # df_test=pd.read_csv(test_data_path)
        #Data contains only apartments and no villas/houses so no column for house_type

        #Data Cleaning
        df=df.drop(['Posted On','Area Type','Area Locality','Tenant Preferred','Point of Contact'],axis='columns')

        #Encoding Categorical Data

        #One hot Encoding City
        df=pd.get_dummies(df, columns=["City"], prefix="City", drop_first=True)

        # Make sure the test dataframe has the same City dummy columns as training
        city_cols = [c for c in df.columns if c.startswith("City_")]
        # df_test = pd.get_dummies(df_test, columns=["City"], prefix="City", drop_first=True)
        city=df_test['City']
        df_test.drop(columns=['City'], inplace=True)
        # Add any missing city dummy columns to df_test (set to 0)
        for c in city_cols:
                if c not in df_test.columns:
                        df_test[c] = False
        if 'City_' + city.values[0] in df_test.columns:
                df_test['City_' + city.values[0]] = True                
        # # Remove any unexpected city dummy columns in df_test that weren't in training
        # for c in list(df_test.columns):
        #         if c.startswith("City_") and c not in city_cols:
        #                 df_test.drop(columns=[c], inplace=True)



        #Label Encoding Furinishing Status
        le = LabelEncoder()
        df['Furnishing Status'] = le.fit_transform(df['Furnishing Status'])
        df_test['Furnishing Status'] = le.transform(df_test['Furnishing Status'])


        # Split the 'Floor' column into the floor value and the total floors using vectorized string ops.
        # Use split upon the text 'out of' : left part becomes 'Floor', right part becomes 'Total Floors'.
        parts = df['Floor'].astype(str).str.split('out of', expand=True)
        df['Floor'] = parts[0].astype(str).str.strip()
        df['Total Floors'] = parts[1].astype(str).str.strip()

        #print(df['Floor'].unique())
        # map named basement/ground levels to numbers and convert to numeric
        df['Floor'] = df['Floor'].replace({'Ground': '0', 'Lower Basement': '-2', 'Upper Basement': '-1'})
        df['Floor'] = pd.to_numeric(df['Floor'])


        #Repeat for test data
        # Use split upon the text 'out of' : left part becomes 'Floor', right part becomes 'Total Floors'.
        parts = df_test['Floor'].astype(str).str.split('out of', expand=True)
        df_test['Floor'] = parts[0].astype(str).str.strip()
        df_test['Total Floors'] = parts[1].astype(str).str.strip()

        #print(df['Floor'].unique())
        # map named basement/ground levels to numbers and convert to numeric
        df_test['Floor'] = df_test['Floor'].replace({'Ground': '0', 'Lower Basement': '-2', 'Upper Basement': '-1'})
        df_test['Floor'] = pd.to_numeric(df_test['Floor'])
        


        #print(df['Total Floors'].unique())
        # print(df[df['Total Floors']=='None'])
        # 4 rows had 'None' as Total Floors, drop these rows and convert rest to numeric
        df.drop(df[df['Total Floors']=='None'].index, inplace=True)
        df['Total Floors'] = pd.to_numeric(df['Total Floors'])



        # Removing outliers

        # print(df.head())
        # def replace_outliers(col):
        #     q1 = np.percentile(np.array(df[col].values), 25)
        #     q3 = np.percentile(np.array(df[col].values), 75)
        #     iqr = q3 - q1
        #     lower_bound = q1 - 1.5 * iqr
        #     upper_bound = q3 + 1.5 * iqr
        
        #     # Calculate mean (or median) to replace outliers
        #     m_value = np.mean(df[col])   

        #     # Replace both upper and lower outliers
        #     df[col] = np.where(
        #         (df[col] > upper_bound) | (df[col] < lower_bound),
        #         m_value,
        #         df[col]
        #     )

        # for key in df.keys():
        #     replace_outliers(key) 

        # Custom outlier removal based on domain knowledge yields better results
        df = df[df["Rent"] <= 300000]   # remove properties with excessively high rent
        df = df[df["Size"] <= 5000]     # remove properties larger than 5000 sq. ft.
        df = df[df["Total Floors"] <= 78]   # remove buildings taller than 78 floors

        


        # #Correlation heatmap to identify relationships between features
        # sns.set(style="whitegrid")
        # corr_matrix = df.corr(numeric_only=True)
        # plt.figure(figsize=(12, 8))
        # sns.heatmap(
        #     corr_matrix,
        #     annot=True,         # Show correlation coefficients
        #     fmt=".2f",           # Format for annotations
        #     cmap='coolwarm',     # Color scheme
        #     square=True,         # Make cells square
        #     linewidths=0.5,      # Lines between cells
        #     cbar_kws={"shrink": 0.75}  # Colorbar settings
        # )
        # plt.title("Correlation Heatmap", fontsize=16)
        # plt.tight_layout()
        # plt.show()


        # #Splitting data into X and y
        # X=df.drop(columns=['Rent'])
        # y=df["Rent"]


        # #Dictionary to store results
        # dict={
        #         "Name":["Multi Regression","Decision Tree","Random Forest"],
        #         "MSE":[],
        #         "MAE":[],
        #         "RMSE":[],
        #         "R2":[]
        # }



        # Splitting the dataset into training and testing sets 80-20 split
        # x_train,x_test,y_train,y_test =  train_test_split(X,y,test_size=0.2,random_state=42)

        # Scaling the data
        sc=StandardScaler()
        x_train=sc.fit_transform(X)
        x_test=sc.transform(df_test)

        # #Multiple Linear Regression
        # reg_mod = LinearRegression()
        # reg_mod.fit(x_train, y_train)

        # y_pred = reg_mod.predict(x_test)



        # mse = mean_squared_error(y_test, y_pred)
        # mae = mean_absolute_error(y_test, y_pred)
        # r2 = r2_score(y_test, y_pred)
        # rmse = np.sqrt(mse)


        # dict["MSE"].append(mse)
        # dict["MAE"].append(mae)
        # dict["R2"].append(r2)
        # dict["RMSE"].append(rmse)

        # #Decision Tree
        # regressor=DecisionTreeRegressor(random_state=0)
        # regressor.fit(x_train,y_train)
        # y_pred=regressor.predict(x_test)

        # mse = mean_squared_error(y_test, y_pred)
        # mae = mean_absolute_error(y_test, y_pred)
        # r2 = r2_score(y_test, y_pred)
        # rmse = np.sqrt(mse)

        # dict["MSE"].append(mse)
        # dict["MAE"].append(mae)
        # dict["R2"].append(r2)
        # dict["RMSE"].append(rmse)



        # Random Forest
        regressor=RandomForestRegressor(random_state=0)
        regressor.fit(x_train,y)
        y_pred=regressor.predict(x_test)
        return y_pred
        # mse = mean_squared_error(y_test, y_pred)
        # mae = mean_absolute_error(y_test, y_pred)
        # r2 = r2_score(y_test, y_pred)
        # rmse = np.sqrt(mse)

        # dict["MSE"].append(mse)
        # dict["MAE"].append(mae)
        # dict["R2"].append(r2)
        # dict["RMSE"].append(rmse)

        # results=pd.DataFrame(dict)

        # print(results)


#Based on the results Random Forest performs the best among the three models tested.
#                Name           MSE           MAE          RMSE        R2
# 0  Multi Regression  5.990445e+08  15154.751770  24475.386409  0.640333
# 1     Decision Tree  6.385775e+08  12443.358582  25270.091819  0.616597
# 2     Random Forest  3.743654e+08   9788.769561  19348.525716  0.775231

