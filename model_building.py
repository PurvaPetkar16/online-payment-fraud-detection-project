import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as sp
from tabulate import tabulate
import random
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'    #this command enables the warning and info of tensorflow
import tensorflow as tf


#read csv file
df = pd.read_csv("D:/Online payment fraud detection/onlinefraud.csv/onlinefraud.csv")
#data preprocessing
df['type'] = df['type'].map({'PAYMENT':0, 'CASH_IN':1, 'DEBIT':2, 'CASH_OUT':3,'TRANSFER':4})

df['quantity'] = pd.cut(df['amount'], 5, labels=['very low','low','moderate','high','very high'])

df['oldbalanceOrg_amt'] = pd.cut(df['oldbalanceOrg'], 5, labels=['very low','low','moderate','high','very high'])

df['oldbalanceDest_amt'] = pd.cut(df['oldbalanceDest'], 5, labels=['very low', 'low', 'moderate', 'high', 'very high'])

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.metrics import classification_report, roc_curve, auc, ConfusionMatrixDisplay
from imblearn.under_sampling import RandomUnderSampler

seed=42
np.random.seed(seed)
tf.random.set_seed(seed)

X=df.copy()
X.drop(['nameOrig', 'newbalanceOrig', 'nameDest', 'newbalanceDest', 'quantity', 'oldbalanceDest_amt','oldbalanceOrg_amt'], axis=1, inplace=True)
y=X.pop('isFraud')

#stratified train-test split
skfold=StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
for train_idx, test_idx in skfold.split(X,y):
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx],y.iloc[test_idx]

sc=StandardScaler()
scaled_train= sc.fit_transform(X_train)
scaled_test= sc.fit_transform(X_test)
X_train = pd.DataFrame(scaled_train, index=X_train.index, columns=X_train.columns)
X_test = pd.DataFrame(scaled_test, index=X_test.index, columns=X_test.columns)

X_train, y_train = RandomUnderSampler(sampling_strategy='majority').fit_resample(X_train,y_train)
#print(X_train,y_train) 

def model_comparison_evaluate(classifiers, X,y):
    print('K-fold  Cross-Validation: \n')
    for name, model in classifiers.items():
        print('{}:'.format(name))

        scoring= ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']

        for score in scoring:
            scores= cross_val_score(model,X,y, scoring=score, cv=skfold, n_jobs=1)
            print('Mean {} score: {:.3f} ({:.3f})'.format(score, scores.mean(), scores.std()))

        print('\n')

classifiers= {'Random Forest Classifier' :RandomForestClassifier(class_weight='balanced',random_state=seed),
              'Logistic Regression': LogisticRegression(class_weight='balanced', random_state=seed)
             }

#print(model_comparison_evaluate(classifiers, X_train, y_train))


#our model
model=RandomForestClassifier(class_weight='balanced',random_state=seed)
model.fit(X_train,y_train)
y_pred= model.predict(X_test)
y_pred_score=model.predict_proba(X_test)[:,1]
print('Random Forest Classifier:')
print(classification_report(y_pred, y_test, labels=[0,1], target_names=['Non-Fraud [0]','Fraud [1]']), '\n')

fig, ax=plt.subplots(1,2,figsize=(20,5))
ax[0].set_title('Confusion matrix of Random Forest Model:')
ConfusionMatrixDisplay.from_predictions(y_test,y_pred, colorbar=False, values_format='', cmap='crest', ax=ax[0])
ax[0].grid(False)

fpr,tpr,thresholds= roc_curve(y_test,y_pred_score)
roc_auc= auc(fpr,tpr)
ax[1].set_title('ROC curve - Random Forest Classifier')
ax[1].plot(fpr,tpr,label='AUC= %0.3f' %roc_auc, c='steelblue')
ax[1].plot([0,1],[0,1], '--', c='lightsteelblue')
ax[1].legend(loc='lower right')
ax[1].set_ylabel('True Positive Rate')
ax[1].set_xlabel('False Positive Rate')
plt.show()
    