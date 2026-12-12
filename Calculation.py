import numpy as np
import pandas as pd

#-------------------------------------------------------------------------------------------------------------
#calculate COST
#enteries are Matrixes
def func(W ,B ,X):
    y = (X@W) +B
    return y

#enteries are Matrixes
def cost(price ,W ,B ,X):
    n = price.shape[0]
    j = np.sum((price - func(W ,B ,X))**2)/(2*n)
    return j

#-------------------------------------------------------------------------------------------------------------
#-------------------------------------------------------------------------------------------------------------
#calculate Gradient Descent

# price: []200*1  ,  W: []3*1  ,  X: []200*3  ,  B: number
def dw_func(price ,W ,B ,X):
    n = X.shape[0]
    y = ((X.T)@(X@W - price + B))/n
    return y


# price: []200*1  ,  W: []3*1  ,  X: []200*3  ,  B: number
def db_func(price ,W ,B ,X):
    n = X.shape[0]
    y = (np.sum(X@W + B - price))/n
    return y

# price: []200*1  ,  W: []3*1  ,  X: []200*3  ,  B: number  , alpha: number
def gradient_descent(price ,W ,B ,X ,alpha):
    w_p = W - alpha*dw_func(price ,W ,B ,X)
    b_p = B - alpha*db_func(price ,W ,B ,X)
    return w_p ,b_p
#-------------------------------------------------------------------------------------------------------------

#normalize and create array with nimalized featurs
def build_arr(df, features, mu, sigma):
    cols = []
    for col in features:
        one_col = np.array((df[col] - mu[col]) / sigma[col]).reshape(-1, 1)
        cols.append(one_col)
    return np.concatenate(cols, axis=1)