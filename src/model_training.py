from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
import xgboost as xgb




def train_models(df):
X = df.drop('label', axis=1)
y = df['label']


X_train, X_test, y_train, y_test = train_test_split(
X, y, test_size=0.2, random_state=42
)


smote = SMOTE()
X_train, y_train = smote.fit_resample(X_train, y_train)


models = {
'Logistic Regression': LogisticRegression(),
'SVM': SVC(),
'Decision Tree': DecisionTreeClassifier(),
'KNN': KNeighborsClassifier(),
'Random Forest': RandomForestClassifier(),
'Gradient Boosting': GradientBoostingClassifier(),
'XGBoost': xgb.XGBClassifier()
}


results = {}
for name, model in models.items():
model.fit(X_train, y_train)
results[name] = model.predict(X_test)


return results, y_test