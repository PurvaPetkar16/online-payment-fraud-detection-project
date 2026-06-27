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

numeric_df = df.select_dtypes(include='number')
corr_matrix= numeric_df.corr(method='spearman')
sns.heatmap(corr_matrix, cbar=True, annot=True, mask=np.triu(np.ones_like(corr_matrix, dtype=bool)), fmt='.3f', cmap='PuBu')
plt.title('Correlation')
plt.show()