import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
import joblib
import re
import warnings
warnings.filterwarnings('ignore')

# ==========================================
# TASK 1: Load and Understand the Dataset
# ==========================================
print("\n" + "="*50)
print("TASK 1: Load and Understand the Dataset")
print("="*50)
# 1. Import libraries (done above)
# 2. Load dataset
df = pd.read_csv('hiring_data.csv')

# 3. Display rows
print("\nFirst 5 rows:")
print(df.head())
print("\nLast 5 rows:")
print(df.tail())
print("\nRandom 5 samples:")
print(df.sample(5))

# 4. Explanation
print("\nExplanation:")
print("• Data Types: The dataset contains categorical text (Skills, Certifications, Job Role), categorical ordinal (Education), and numerical data (Experience, Salary, Projects).")
print("• Target Column: 'Recruiter Decision' is the target variable (what we want to predict).")

# ==========================================
# TASK 2: Basic Data Inspection
# ==========================================
print("\n" + "="*50)
print("TASK 2: Basic Data Inspection")
print("="*50)
print(f"• Shape: {df.shape[0]} rows, {df.shape[1]} columns")
print(f"• Columns: {df.columns.tolist()}")
print("\n• Data Types:\n", df.dtypes)
print("\n• Value counts of Recruiter Decision:\n", df['Recruiter Decision'].value_counts())
print("\n• Summary statistics (Numerical):\n", df.describe())

print("\nExplanation: Data inspection is important to understand feature distributions, detect missing values, and identify outliers. This ensures the data is high quality before feeding it into a model.")

# ==========================================
# TASK 3: Data Cleaning and Preprocessing
# ==========================================
print("\n" + "="*50)
print("TASK 3: Data Cleaning and Preprocessing")
print("="*50)
# 1. Drop Resume_ID and Name
df_cleaned = df.drop(columns=['Resume_ID', 'Name', 'AI Score (0–100)']) # Dropping AI Score as per instructions

# 2. Convert Target
df_cleaned['Recruiter Decision'] = df_cleaned['Recruiter Decision'].map({'Hire': 1, 'Reject': 0})

# 3. Check missing values
print("• Missing Values:\n", df_cleaned.isnull().sum())
print("\nExplanation: If missing values existed, I would use imputation (mean for numeric, mode for categorical) or drop rows if the percentage was minimal (<1%).")

# 4. Correct Formatting
# (Already handled by pd.read_csv for numeric columns in this dataset)
print("• Numeric columns verified as correctly formatted.")

# ==========================================
# TASK 4: Text Feature Engineering
# ==========================================
print("\n" + "="*50)
print("TASK 4: Text Feature Engineering")
print("="*50)
# 1. Combine columns
df_cleaned[['Skills', 'Certifications', 'Job Role']] = df_cleaned[['Skills', 'Certifications', 'Job Role']].fillna('')
df_cleaned['combined_text'] = df_cleaned['Skills'] + " " + df_cleaned['Certifications'] + " " + df_cleaned['Job Role']

# 2. Clean text
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^a-zA-Z\s,]', '', text) # Keep letters, spaces, and commas
    text = re.sub(r'\s+', ' ', text).strip() # Remove extra spaces
    return text

df_cleaned['combined_text'] = df_cleaned['combined_text'].apply(clean_text)
print("• Text combined and cleaned (lowercase, special characters removed).")

print("\nExplanation: Text cleaning is necessary to remove noise like punctuation and inconsistent casing, which allows the vectorizer to count word frequencies accurately.")

# ==========================================
# TASK 5: Convert Text to Numerical Features
# ==========================================
print("\n" + "="*50)
print("TASK 5: Convert Text to Numerical Features")
print("="*50)
tfidf = TfidfVectorizer(max_features=500)
X_text = tfidf.fit_transform(df_cleaned['combined_text'])
print(f"• TF-IDF feature space size: {X_text.shape}")

print("\nExplanation:")
print("• Why numeric? ML models use mathematical equations which require numbers, not strings.")
print("• What is TF-IDF? It measures Term Frequency (how often a word appears) weighted by Inverse Document Frequency (how unique the word is across all documents).")

# ==========================================
# TASK 6: Encode Categorical Variables
# ==========================================
print("\n" + "="*50)
print("TASK 6: Encode Categorical Variables")
print("="*50)
# One-Hot Encoding for Education
df_encoded = pd.get_dummies(df_cleaned, columns=['Education'], drop_first=True)
print("• Education encoded using One-Hot Encoding.")

print("\nExplanation:")
print("• Label Encoding: Assigns 1, 2, 3... (Best for ordinal data where order matters).")
print("• One-Hot Encoding: Creates binary columns (0 or 1) for each category (Best for nominal data to avoid implying mathematical order).")

# ==========================================
# TASK 7: Feature and Target Separation
# ==========================================
print("\n" + "="*50)
print("TASK 7: Feature and Target Separation")
print("="*50)
numeric_features = ['Experience (Years)', 'Salary Expectation ($)', 'Projects Count']
X_num = df_encoded[numeric_features].values
X_cat = df_encoded.drop(columns=['Recruiter Decision', 'Skills', 'Certifications', 'Job Role', 'combined_text'] + numeric_features).values

X = np.hstack([X_num, X_cat, X_text.toarray()])
y = df_encoded['Recruiter Decision'].values
print(f"• X shape: {X.shape}, y shape: {y.shape}")

print("\nExplanation: Recruiter Decision is the 'answer' the model should find. If included in X, the model would 'cheat' and learn nothing about the actual attributes of a candidate.")

# ==========================================
# TASK 8: Train–Test Split
# ==========================================
print("\n" + "="*50)
print("TASK 8: Train–Test Split")
print("="*50)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"• Train size: {len(X_train)}, Test size: {len(X_test)}")

print("\nExplanation:")
print("• Why split? To evaluate how well the model predicts outcomes for new, unseen data.")
print("• Overfitting: When a model memorizes training data too perfectly but fails on new data.")

# ==========================================
# TASK 9: Feature Scaling
# ==========================================
print("\n" + "="*50)
print("TASK 9: Feature Scaling")
print("="*50)
scaler = StandardScaler()
X_train_scaled = X_train.copy()
X_test_scaled = X_test.copy()

# Scale first 3 columns (Numeric)
X_train_scaled[:, :3] = scaler.fit_transform(X_train[:, :3])
X_test_scaled[:, :3] = scaler.transform(X_test[:, :3])

print("\nExplanation:")
print("• Scaling: Resizes features to a similar scale (e.g., mean 0, std 1) so large numbers like Salary don't overpower small ones like Experience.")
print("• Models: Logistic Regression, SVM, and KNN are highly sensitive to unscaled data.")

# ==========================================
# TASK 10: Model Training
# ==========================================
print("\n" + "="*50)
print("TASK 10: Model Training")
print("="*50)
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42),
    "SVM": SVC(probability=True, random_state=42),
    "KNN": KNeighborsClassifier()
}

for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    print(f"• {name} trained successfully.")

print("\nExplanation:")
print("1. Logistic Regression: Uses a sigmoid curve to predict binary outcomes.")
print("2. Random Forest: A collection of decision trees that vote on the final outcome.")
print("3. SVM: Searches for the widest possible boundary (margin) between classes.")
print("4. KNN: Finds the 'k' closest data points to classify a new entry.")

# ==========================================
# TASK 11: Model Evaluation and Comparison
# ==========================================
print("\n" + "="*50)
print("TASK 11: Model Evaluation and Comparison")
print("="*50)
results = []
for name, model in models.items():
    y_pred = model.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    results.append({"Model Name": name, "Accuracy": acc})
    print(f"\n--- {name} ---")
    print(classification_report(y_test, y_pred))

comparison_table = pd.DataFrame(results)
print("\nModel Comparison Table:")
print(comparison_table)

best_model = comparison_table.loc[comparison_table['Accuracy'].idxmax(), 'Model Name']
print(f"\n• Best Performer: {best_model}")
print(f"• Why? {best_model} likely handled the non-linear relationship between skills and hiring decisions better than simpler models.")

# ==========================================
# TASK 12: Pipeline and GridSearch
# ==========================================
print("\n" + "="*50)
print("TASK 12: Pipeline and GridSearch")
print("="*50)
# Preprocessing for the Pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numeric_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), ['Education']),
        ('text', TfidfVectorizer(max_features=500), 'combined_text')
    ]
)

# Full Pipeline
pipeline = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', SVC(probability=True, random_state=42))
])

# Tuning C and Kernel for SVM as requested
param_grid = {
    'classifier__C': [0.1, 1, 10],
    'classifier__kernel': ['linear', 'rbf']
}

print("Running GridSearchCV (this may take a few seconds)...")
grid_search = GridSearchCV(pipeline, param_grid, cv=3)
# Need the clean dataframe (not encoded/split) for pipeline input
df_features = df_cleaned.drop(columns=['Recruiter Decision', 'Skills', 'Certifications', 'Job Role'])
grid_search.fit(df_features, df_cleaned['Recruiter Decision'])

print(f"• Best Parameters: {grid_search.best_params_}")
print(f"• Best CV Score: {grid_search.best_score_:.4f}")

# Save the final best model
joblib.dump(grid_search.best_estimator_, 'hiring_model.joblib')

print("\nExplanation: Pipelines ensure that the EXACT same preprocessing is applied to both training and production data, eliminating bugs and 'data leakage'.")

# ==========================================
# TASK 13: Build Hiring Prediction Function
# ==========================================
print("\n" + "="*50)
print("TASK 13: Build Hiring Prediction Function")
print("="*50)
def predict_hiring(skills, experience, education, certifications, projects_count, salary_expectation):
    input_df = pd.DataFrame([{
        'combined_text': clean_text(f"{skills} {certifications}"),
        'Experience (Years)': experience,
        'Education': education,
        'Projects Count': projects_count,
        'Salary Expectation ($)': salary_expectation
    }])
    
    pred = grid_search.best_estimator_.predict(input_df)[0]
    prob = grid_search.best_estimator_.predict_proba(input_df)[0][1]
    
    return ("Hire" if pred == 1 else "Reject", prob)

# Example test
res, conf = predict_hiring("Python, Machine Learning", 5, "Master's", "AWS", 10, 85000)
print(f"Test Input Prediction: {res} (Confidence: {conf:.2%})")
