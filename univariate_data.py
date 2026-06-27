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
#print(df['step'].value_counts())

#to find which transaction has occured maximum
ax=sns.countplot(x='type', data=df, palette='PuBu')
plt.title('Count Plot of Transaction Type')
plt.legend(loc='upper left')
plt.ylabel('Number of Transactions')
plt.show()

#to find distribution of transaction amount we uses kdeplot
sns.kdeplot(df['amount'], linewidth=4)
plt.title('Distribution of transaction amount')
plt.show()

print(df['nameOrig'].value_counts())

#oldbalanceOrg
sns.kdeplot(df['oldbalanceOrg'], linewidth=4)
plt.title('distribution of transaction amount')
plt.show()

#newbalanceOrig
sns.kdeplot(df['newbalanceOrig'], linewidth=4)
plt.title('distribution of transaction amount')
plt.show()

print(df['nameDest'].value_counts())

#oldbalanceDest
sns.kdeplot(df['oldbalanceDest'], linewidth=4)
plt.title('distribution of transaction amount')
plt.show()

#newbalanceDest
sns.kdeplot(df['newbalanceDest'], linewidth=4)
plt.title('distribution of transaction amount')
plt.show()

#to find the number of fradulent transactions
ax=sns.countplot(x='isFraud', data=df, palette='PuBu')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Count Plot of Fraud Transaction')
plt.ylabel('Number of Transactions')
plt.show()

