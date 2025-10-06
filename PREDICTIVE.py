# CREATE A PREDICTIVE MODEL USING SCIKIT-LEARN TO CLASSIFY OR PREDICT OUTCOMES FROM A DATASET (E.G., SPAM EMAIL DETECTION). DELIVERABLE: A JUPYTER NOTEBOOK SHOWCASING THE MODEL'S IMPLEMENTATION AND EVALUATION.

# Spam Email Detection with Scikit-Learn

# Step 1: Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Step 2: Load Dataset (SMS Spam Collection Dataset example)
# Dataset can be downloaded from UCI ML Repo or Kaggle
url = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
df = pd.read_csv(url, sep="\t", header=None, names=["label", "message"])

print(df.head())

# Step 3: Encode labels
df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})

# Step 4: Train/Test Split
X = df['message']
y = df['label_num']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Step 5: Build Pipeline (Vectorization + TF-IDF + Classifier)
text_clf = Pipeline([
    ('vect', CountVectorizer(stop_words='english')),
    ('tfidf', TfidfTransformer()),
    ('clf', MultinomialNB()),
])

# Step 6: Train Model
text_clf.fit(X_train, y_train)

# Step 7: Predictions
y_pred = text_clf.predict(X_test)

# Step 8: Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Ham', 'Spam'], yticklabels=['Ham', 'Spam'])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Step 9: Test on Custom Messages
sample_messages = [
    "Congratulations! You have won $1000 cash prize. Call now!",
    "Hey, are we still meeting tomorrow?",
    "URGENT! Free entry to win an iPhone. Reply WIN now."
]

print("\nSample Predictions:")
print(text_clf.predict(sample_messages))
