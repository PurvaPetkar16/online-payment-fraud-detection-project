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

#to find in which types fraud occurs
fig, ax=plt.subplots(1,2,figsize=(20,5))

sns.countplot(x='type',data=df,hue='isFraud',palette='PuBu', ax=ax[0])
for container in ax[0].containers:
    ax[0].bar_label(container)
ax[0].set_title('count plot of transaction type')
ax[0].legend(loc='best')
ax[0].set_ylabel('Number of transactions')
plt.show()

df2= df.groupby(['type','isFraud']).size().unstack()
df2.apply(lambda x : round(x/sum(x)*100, 2), axis=1).plot(kind='barh', stacked=True, color=['lightblue','steelblue'], ax=ax[1])
for container in ax[1].containers:
    ax[1].bar_label(container, label_type='center')
ax[1].set_title('Count plot of transaction type')
ax[1].set_ylabel('number of transactions')
ax[1].legend(bbox_to_anchor=(1.05,1),loc='best')
ax[1].grid(axis='y')

plt.show()

#identify which type of transactions have most fraud (small transactions or high transactons)
df['quantity'] = pd.cut(df['amount'], 5, labels=['very low','low','moderate','high','very high'])

ax= sns.countplot(x='quantity',data=df, hue='isFraud',palette='PuBu')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Count plot of amount quantity')
plt.ylabel('number of transactions')
plt.legend(bbox_to_anchor=(1.05,1),loc='upper left')
plt.show()

#among n number of steps which step lead to maximun fradulent transactions

df1=df[df['isFraud']==1]
df2=df1['step'].value_counts().head(10)
ax=df2.plot(kind='bar',color='lightsteelblue')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Top 10 steps that often lead to fraudulent transactions')
plt.ylabel('Number of transactions')
plt.xlabel('Steps')
plt.grid(axis='y')
plt.show()

#find which type of initial customers has high number of fraud transactions according to their account balance before transaction
df['oldbalanceOrg_amt'] = pd.cut(df['oldbalanceOrg'], 5, labels=['very low','low','moderate','high','very high'])

ax= sns.countplot(x='oldbalanceOrg',data=df, hue='isFraud',palette='PuBu')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Count plot of initial customers pre-transaction balance ampunt')
plt.ylabel('number of transactions')
plt.legend(bbox_to_anchor=(1.05,1),loc='upper left')
plt.xlabel('Initial customers pre-transaction balance amount')
plt.show()

#find top 10 intial customers fall for fradulent transactions
df1=df[df['isFraud']==1]
df2=df1['nameOrig'].value_counts().head(10)
ax=df2.plot(kind='bar',color='lightsteelblue')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Top 10 initial customers that fall for fraudulent transactions')
plt.ylabel('Number of transactions')
plt.xlabel('INITIAL CUSTOMERS')
plt.grid(axis='y')
plt.show()

#top 10 receipents that are highly involved in fraud transactions
df1=df[df['isFraud']==1]
df2=df1['nameDest'].value_counts().head(10)
ax=df2.plot(kind='bar',color='lightsteelblue')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Top 10 receipents that are highly involved in fraudulent transactions')
plt.ylabel('Number of transactions')
plt.xlabel('receipents')
plt.grid(axis='y')
plt.show()

#which type of receipents are more likely to involved in fraud transactions according to their pre-transaction account balance

df['oldbalanceDest_amt'] = pd.cut(df['oldbalanceDest'], 5, labels=['very low', 'low', 'moderate', 'high', 'very high'])

ax = sns.countplot(x='oldbalanceDest_amt', data=df, hue='isFraud', palette='PuBu')
for container in ax.containers:
    ax.bar_label(container)
plt.title('Count plot of recipients pre-transaction balance amount')
plt.legend(bbox_to_anchor=(1.05,1), loc='upper left')
plt.ylabel('Number of transactions')
plt.xlabel('Recipient pre-transaction balance amount')
plt.show()