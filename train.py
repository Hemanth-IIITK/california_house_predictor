import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDRegressor
data=fetch_california_housing(as_frame=True)
features = ["MedInc", "HouseAge", "AveRooms", "AveBedrms"]
X=data.data[features]
y=data.target
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
scaler=StandardScaler()
X_train_scaled=scaler.fit_transform(X_train)
X_test_scaled=scaler.transform(X_test)
model=SGDRegressor()
model.fit(X_train_scaled,y_train)
y_pred=model.predict(X_test_scaled)
mae=mean_absolute_error(y_test,y_pred)
mse=mean_squared_error(y_test,y_pred)
r2=r2_score(y_test,y_pred)
print(f"\nModel Performance on Test Set:")
print(f"MAE  : ${mae * 100_000:,.2f}")
print(f"RMSE : ${mse * 100_000:,.2f}")
print(f"R²   : {r2:.4f}")
joblib.dump(model,"model.joblib")
joblib.dump(scaler,"scaler.joblib")
print("\nModel and scaler saved to disk as 'model.joblib' and 'scaler.joblib'.")