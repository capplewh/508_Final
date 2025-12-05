# retrain.py
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from xgboost import XGBClassifier

# 1. Load Data
try:
    df = pd.read_csv('diabetes_data_upload.csv')
    print("✅ Data loaded.")
except FileNotFoundError:
    print("❌ Error: 'diabetes_data_upload.csv' not found. Make sure it is in this folder.")
    exit()

# 2. Preprocessing
# Remove duplicates
df.drop_duplicates(inplace=True)

# Encode Target
le = LabelEncoder()
df['class'] = le.fit_transform(df['class'])
y = df['class']

# Select Features
selected_features = [
    'Polyuria', 'Polydipsia', 'Gender', 'Age', 
    'sudden weight loss', 'partial paresis', 'Irritability', 'Polyphagia'
]
X = df[selected_features]

# Define Pipelines
numeric_features = ['Age']
categorical_features = [c for c in selected_features if c != 'Age']

numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False, drop='first'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', numeric_transformer, numeric_features),
        ('cat', categorical_transformer, categorical_features)
    ])

# 3. Define Model (Best parameters from previous run)
rf_best = RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_depth=None, random_state=42)
xgb_best = XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.2, eval_metric='logloss', random_state=42)

ensemble = VotingClassifier(
    estimators=[('rf', rf_best), ('xgb', xgb_best)], 
    voting='soft', 
    weights=[1, 2] # Using the weights found in your tuning
)

# 4. Create Final Pipeline
model_pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', ensemble)
])

# 5. Train on FULL dataset (Best practice for final deployment)
print("⏳ Training model on full dataset...")
model_pipeline.fit(X, y)
print("✅ Model trained.")

# 6. Save
filename = 'ensemble_voting_model.joblib'
joblib.dump(model_pipeline, filename)
print(f"💾 Model saved successfully to '{filename}' using current sklearn version.")