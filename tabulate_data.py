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

fraud_min_max= [
['amount', df.amount.min(), df.amount.max],
['oldbalanceOrg',df.oldbalanceOrg.min(), df.oldbalanceOrg.max()],
['newbalanceOrig', df.newbalanceOrig.min(), df.newbalanceOrig.max()],
['oldbalanceDest', df.oldbalanceDest.min(), df.oldbalanceDest.max()],
['isFraud',df.isFraud.min(), df.isFraud.max()]
]

print(
    tabulate(
        fraud_min_max,
        headers=['columns','min_value','max_value'],
        numalign='right',
        showindex=True,
        tablefmt='github'

    )
)

