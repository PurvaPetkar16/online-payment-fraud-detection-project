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

print(df.drop("isFlaggedFraud", axis=1, inplace=True))
print(df.info())

print(df.sample(5))

print(df.isnull().sum())