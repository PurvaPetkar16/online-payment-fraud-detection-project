import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import scipy as sp
from tabulate import tabulate
import random
import tensorflow as tf

#read csv file
df = pd.read_csv("D:/Online payment fraud detection/onlinefraud.csv/onlinefraud.csv")
print(df.head())


# downcast (it used to reduce memory usage)
for col in df.columns:
    if df[col].dtype == 'float 64':
        df[col] = pd.to_numeric(df[col], downcast='float')
    if df[col].dtype == 'int 64':
        df[col] = pd.to_numeric(df[col], downcast='unsigned')  

print(df[col])


#use category dtype for categorical column (reduces memory usage)
df['type'] = df['type'].astype('category')
print(df['type'])

#check duplicate values
print(df.duplicated().sum())

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] =(8,6)
plt.show()

