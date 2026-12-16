import scipy as sp
from functools import partial
from sklearn import metrics
import numpy as np
from imblearn.metrics import sensitivity_score, specificity_score


class OptimizedRounder(object):

    def __init__(self):
        self.coef_ = 0

    def _kappa_loss(self, coef, X, y):
        X_p = np.copy(X)
        for i, pred in enumerate(X_p):
            if pred < coef[0]:
                X_p[i] = 0
            elif pred >= coef[0] and pred < coef[1]:
                X_p[i] = 1
            elif pred >= coef[1] and pred < coef[2]:
                X_p[i] = 2
            elif pred >= coef[2] and pred < coef[3]:
                X_p[i] = 3
            else:
                X_p[i] = 4
        # print(y)
        # print(X_p)
        ll = metrics.cohen_kappa_score(y, X_p, weights='quadratic')
        ff = metrics.f1_score(y, X_p, average='macro')
        ss = specificity_score(y, X_p, average='macro')
        return -(ll+ff+ss)

    def fit(self, X, y):
        loss_partial = partial(self._kappa_loss, X=X, y=y)
        initial_coef = [0.5, 1.5, 2.5, 3.5]
        self.coef_ = sp.optimize.minimize(loss_partial, initial_coef, method='nelder-mead')

    def predict(self, X, coef):
        X_p = np.copy(X)
        for i, pred in enumerate(X_p):
            if pred < coef[0]:
                X_p[i] = 0
            elif pred >= coef[0] and pred < coef[1]:
                X_p[i] = 1
            elif pred >= coef[1] and pred < coef[2]:
                X_p[i] = 2
            elif pred >= coef[2] and pred < coef[3]:
                X_p[i] = 3
            else:
                X_p[i] = 4
        return X_p

    def coefficients(self):
        return self.coef_['x']


# def get_lr(cur, epochs):
#     if cur < int(epochs * 0.3):
#         lr = args.lr
#     elif cur < int(epochs * 0.8):
#         lr = args.lr * 0.1
#     else:
#         lr = args.lr * 0.01
#     return lr


# def get_dynamic_lr(cur, epochs):
#     power = 0.9
#     lr = args.lr * (1 - cur / epochs) ** power
#     return lr




class OptimizedF1(object):
    def __init__(self):
        self.coef_ = []

    def _kappa_loss(self, coef, X, y):
        """
        y_hat = argmax(coef*X, axis=-1)
        :param coef: (1D array) weights
        :param X: (2D array)logits
        :param y: (1D array) label
        :return: -f1
        """
        X_p = np.copy(X)
        X_p = coef*X_p
        ll = metrics.f1_score(y, np.argmax(X_p, axis=-1), average='macro')
        return -ll

    def fit(self, X, y):
        # print(y)
        # print(len(set(y)))
        loss_partial = partial(self._kappa_loss, X=X, y=y)
        # initial_coef = [1. for _ in range(len(set(y)))]
        initial_coef = [1. for _ in range(5)]

        self.coef_ = sp.optimize.minimize(loss_partial, initial_coef, method='nelder-mead')

    def predict(self, X, y):
        X_p = np.copy(X)
        X_p = self.coef_['x'] * X_p
        return f1_score(y, np.argmax(X_p, axis=-1), average='macro')

    def coefficients(self):
        return self.coef_['x']