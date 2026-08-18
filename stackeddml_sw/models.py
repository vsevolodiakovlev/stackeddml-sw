
"""
Models for DoubleML with Scikit-learn Stacking and sample weights

Functions:
---------

plr(data, y_name, d_name, x_name_list, weight_name, base_learners_l, base_learners_m, final_learner_l, final_learner_m, sample_weights_on, type_l, type_m, cf_k, cv_k, random_seed, quietly)
    Partially Linear Regression (PLR) model
    last updated: 2026-08-18

irm(data, y_name, d_name, x_name_list, weight_name, base_learners_g, final_learner_g, base_learners_m, final_learner_m, sample_weights_on, type_g, type_m, cf_k, cv_k, random_seed, quietly)
    Interactive Regression Model (IRM)
    last updated: 2026-08-18

DiDcs(data, y_name, d_name, x_name_list, weight_name, base_learners_g, final_learner_g, base_learners_m, final_learner_m, sample_weights_on, type_g, type_m, cf_k, cv_k, random_seed, quietly)
    Difference-in-Differences (DiD) model with repeated cross-section data
    last updated: 2026-08-18

"""

import logging
import numpy as np
import pandas as pd

import doubleml as dml
from typing import List, Any, Dict

from sklearn.ensemble import StackingRegressor
from sklearn.ensemble import StackingClassifier

from sklearn.metrics import accuracy_score 
from sklearn.metrics import mean_squared_error

from sklearn.utils import check_X_y,check_array
from sklearn.utils.validation import check_is_fitted
from sklearn.base import BaseEstimator
from scipy.optimize import nnls 
from scipy.optimize import minimize 

logger = logging.getLogger(__name__)


class ConstrLS(BaseEstimator):
    """
    Constrained least squares, weights sum to 1 and optionally >= 0
    """
    
    _estimator_type="regressor"
    def fit(self, X, y, sample_weight=None) -> "ConstrLS":

        X,y = check_X_y(X,y, accept_sparse=True)
        xdim = X.shape[1]

        #Use nnls to get initial guess
        coef0, rnorm = nnls(X,y)

        #Define minimisation function
        def fn(coef, X, y):
            return np.linalg.norm(X.dot(coef) - y)
        
        #Constraints and bounds
        cons = {'type': 'eq', 'fun': lambda coef: np.sum(coef)-1}
        if self.unit_interval==True:
            bounds = [[0.0,1.0] for i in range(xdim)] 
        else:
            bounds = None

        # Do minimisation
        fit = minimize(fn,coef0,args=(X, y),method='SLSQP',bounds=bounds,constraints=cons)
        self.coef_ = fit.x
        self.is_fitted_ = True
        self.cvalid=X

        return self
        
    def predict(self, X):
        X = check_array(X, accept_sparse=True)
        check_is_fitted(self, 'is_fitted_')
        return np.matmul(X,self.coef_)

    def __init__(self, unit_interval=True):
        self.unit_interval = unit_interval

class ConstrLSClassifier(ConstrLS):
    _estimator_type="classifier"
    def predict_proba(self, X):
        return self.predict(X)

def plr(data, 
        y_name, 
        d_name, 
        x_name_list,  
        weight_name,  
        base_learners_l,
        base_learners_m, 
        final_learner_l = 'NNLS', 
        final_learner_m = 'NNLS', 
        sample_weights_on = True,
        type_l = 'reg',
        type_m = 'reg',
        cf_k = 5, 
        cv_k = 5,
        random_seed = 42,
        quietly = False):

    """
    Partially Linear Regression (PLR) model

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the outcome, treatment, covariates, and sample weights.
    y_name : str
        The name of the outcome variable.
    d_name : str
        The name of the treatment variable.
    x_name_list : list
        A list of column names for the covariates.
    weight_name : str
        The name of the sample weights column.
    base_learners_l : list
        A list of stacking base learners for the nuisance function l(X).
    base_learners_m : list
        A list of stacking base learners for the nuisance function m(X).
    final_learner_l : str
        Stacking final learner for the nuisance function l(X).
    final_learner_m : str
        Stacking final learner for the nuisance function m(X).
    sample_weights_on : bool
        Whether to use sample weights.
    type_l : str
        The type of the l model ('reg' for regression, 'class' for classification).
    type_m : str
        The type of the m model ('reg' for regression, 'class' for classification).
    cf_k : int
        The number of cross-fitting folds.
    cv_k : int
        The number of cross-validation folds.
    random_seed : int
        The random seed for reproducibility.
    quietly : bool
        Whether to print progress messages.

    Returns
    -------
    result : dict
        A dictionary containing the estimated parameters and other results.

    Description
    -----------
    This function implements the Partially Linear Regression (PLR) model using Double Machine Learning (DML) with Scikit-learn Stacking and sample weights. It estimates the nuisance functions l(X) = E[Y|X] and m(X) = E[D|X] using cross-fitting and stacked base learners, and then fits the PLR model using the estimated nuisance parameters.

    """

    # 1. Preliminaries

    def print_q(shhhh, message, *args):
        if shhhh == False:
            logger.info(message, *args)

    def sort_ndarray(thingy):
        if len(thingy.shape) == 1:
            sorted_thingy = np.sort(thingy)
        else:
            sorted_thingy = thingy[np.argsort(thingy[:,0])]
        return sorted_thingy

    print_q(quietly,  '')
    print_q(quietly, 'Double ML with Scikit-learn Stacking and sample weights initialised...')

    print_q(quietly,  '')
    print_q(quietly, 'model: Partially Linear Regression')

    if sample_weights_on == True:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights ON')
    else:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights OFF')

    # Cross-fitting: define cross-fitting folds
    def kfold_indices(data, k):
        fold_size = len(data) // k
        indices = np.arange(fold_size*k)
        unused = np.arange(start = fold_size * k, stop = len(data)) # indices that are not allocated to any folds
        folds = []
        sampled = []
        rng = np.random.default_rng(seed=random_seed) # random number generator
        for i in range(k):
            # from the pool of indices get those that have not been sampled
            available = np.setdiff1d(ar1=indices, ar2=sampled, assume_unique=True) 
            # sample test indices from the available indices
            test_indices = sort_ndarray(rng.choice(a=available, size=fold_size, replace=False, shuffle=True))
            # sent the rest of available indices to the train set
            train_indices = sort_ndarray(np.setdiff1d(ar1=indices, ar2=test_indices, assume_unique=True))
            # append the new folds to the set of folds
            folds.append((train_indices, test_indices))
            # add the test indices to the list of indices that have been sampled
            sampled = np.concatenate((sampled, test_indices))
        return folds, unused

    # 2. Predicting the l model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating l(X) = E[Y|X] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the l model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    if sample_weights_on == True:
            w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the l model
    if type_l == 'class':
        if final_learner_l == 'NNLS':
            stacking_l = StackingClassifier(estimators=base_learners_l, 
                                        final_estimator=ConstrLSClassifier(), 
                                        cv=cv_k)
        else:
            stacking_l = StackingClassifier(estimators=base_learners_l, 
                                        final_estimator=final_learner_l, 
                                        cv=cv_k)
    elif type_l == 'reg':
        if final_learner_l == 'NNLS':
            stacking_l = StackingRegressor(estimators=base_learners_l, 
                                        final_estimator=ConstrLS(), 
                                        cv=cv_k)
        else:
            stacking_l = StackingRegressor(estimators=base_learners_l, 
                                        final_estimator=final_learner_l, 
                                        cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_l]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_l))

    # Get the fold indices
    fold_indices, unused = kfold_indices(X, k=cf_k)
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_l
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices, test_indices in fold_indices:
        if sample_weights_on == True:
            X_train, y_train, w_train = X[train_indices], y[train_indices], w[train_indices]
            X_test, y_test, w_test = X[test_indices], y[test_indices], w[test_indices]
        else:
            X_train, y_train = X[train_indices], y[train_indices]
            X_test, y_test = X[test_indices], y[test_indices]

        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train, y_train, sample_weight=w_train)
        else:
            model.fit(X_train, y_train, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test) # predict
        y_pred_ind = np.column_stack((test_indices, y_pred)) # index
        predictions = np.concatenate((predictions, y_pred_ind)) # append to the list
        
        # Predicted probability (classification only)
        if type_l == 'class':
            y_prob = model.predict_proba(X_test)[:,1] # predict
            y_prob_ind = np.column_stack((test_indices, y_prob)) # index
            pred_probs = np.concatenate((pred_probs, y_prob_ind)) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((test_indices, y_test))
        y_check = np.concatenate((y_check, y_ind))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_l == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=w_test)
            elif type_l == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=w_test)
        else:
            if type_l == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=None)
            elif type_l == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    l_pred = sort_ndarray(predictions)
    l_prob = sort_ndarray(pred_probs)
    l_y_check = sort_ndarray(y_check)

    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    l_stack_coef = stack_coef
    print_q(quietly,  '')
    print_q(quietly, 'l(X) prediction results')
    print_q(quietly, '-----------------------')
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_l == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_l == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(l_pred[:,1])/len(l_pred[:,1]))
    if type_l == 'class':
        print_q(quietly, "Mean predicted probability:", sum(l_prob[:,1])/len(l_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 3. Predicting the m model

    print_q(quietly,  '')
    print_q(quietly, 'Estimating m(X) = E[D|X] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the m model
    y = data.copy()[d_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    if sample_weights_on == True:
        w = data.copy()[weight_name].to_numpy()
    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the m model
    if type_m == 'class':
        stacking_m = StackingClassifier(estimators=base_learners_m, 
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)
    elif type_m == 'reg':
        stacking_m = StackingRegressor(estimators=base_learners_m,
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_m]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_m))

    # Get the fold indices
    fold_indices, unused = kfold_indices(X, k=cf_k)
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_m
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices, test_indices in fold_indices:

        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')
        fold_n += 1

        if sample_weights_on == True:
            X_train, y_train, w_train = X[train_indices], y[train_indices], w[train_indices]
            X_test, y_test, w_test = X[test_indices], y[test_indices], w[test_indices]
        else:
            X_train, y_train = X[train_indices], y[train_indices]
            X_test, y_test = X[test_indices], y[test_indices]

        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train, y_train, sample_weight=w_train)
        else:
            model.fit(X_train, y_train, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test) # predict
        y_pred_ind = np.column_stack((test_indices, y_pred)) # index
        predictions = np.concatenate((predictions, y_pred_ind)) # append to the list
        
        # Predicted probability (classification only)
        if type_m == 'class':
            y_prob = model.predict_proba(X_test)[:,1] # predict
            y_prob_ind = np.column_stack((test_indices, y_prob)) # index
            pred_probs = np.concatenate((pred_probs, y_prob_ind)) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((test_indices, y_test))
        y_check = np.concatenate((y_check, y_ind))
        
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=w_test)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=w_test)
        else:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=None)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)
        
        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    m_pred = sort_ndarray(predictions)
    m_prob = sort_ndarray(pred_probs)
    m_y_check = sort_ndarray(y_check)

    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    m_stack_coef = stack_coef
    print_q(quietly,  '')
    print_q(quietly, 'm(X) prediction results')
    print_q(quietly, '-----------------------')
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_m == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_m == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(m_pred[:,1])/len(m_pred[:,1]))
    if type_m == 'class':
        print_q(quietly, "Mean predicted probability:", sum(m_prob[:,1])/len(m_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 4. Double ML with the external predictions

    print_q(quietly,  '')
    print_q(quietly, 'Estimating the PLR model with external predictions...')

    if type_l == 'class':
        ml_l_hat_w = np.delete(l_prob, np.where(np.isin(l_prob[:,0], unused)), axis=0)[:,1]
    elif type_l == 'reg':
        ml_l_hat_w = np.delete(l_pred, np.where(np.isin(l_pred[:,0], unused)), axis=0)[:,1]

    if type_m == 'class':
        ml_m_hat_w = np.delete(m_prob, np.where(np.isin(m_prob[:,0], unused)), axis=0)[:,1]
    elif type_m == 'reg':
        ml_m_hat_w = np.delete(m_pred, np.where(np.isin(m_pred[:,0], unused)), axis=0)[:,1]

    pred_dict_w = {d_name: {
        "ml_l": ml_l_hat_w.reshape(-1, 1),
        "ml_m": ml_m_hat_w.reshape(-1, 1),
        }
    }

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'D = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))

    # Truncate DoubleMLData data-backend to match the cross-validated predictions
    
    data_dml_base = dml.DoubleMLData(data.drop(unused),
                                        y_col=y_name,
                                        d_cols=d_name,
                                        x_cols=x_name_list)
    
    print_q(quietly,  '')
    print_q(quietly, 'DoubleMLData (data-backend of DoubleML) for basic model')
    print_q(quietly, '-------------------------------------------------------')
    print_q(quietly, data_dml_base)
    print_q(quietly, str(len(unused)) + ' unused observations: ' + str(unused))
    print_q(quietly,  '')

    dml_plr = dml.DoubleMLPLR(data_dml_base,
                            ml_l = dml.utils.DMLDummyClassifier(),
                            ml_m = dml.utils.DMLDummyClassifier())

    dml_plr.fit(external_predictions=pred_dict_w)

    print_q(quietly, 'DoubleMLPLR model estimation results')
    print_q(quietly, '-----------------------------------')
    print_q(quietly, dml_plr.summary)
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    print_q(quietly,  '')
    print_q(quietly, 'Code checks')
    print_q(quietly, '-----------')
    print_q(quietly, 'The l model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(l_prob[:,0]) == len(np.unique(l_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(l_y_check, np.where(np.isin(l_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused).to_numpy(), False, invert=True)[0]))
    print_q(quietly, 'The m model:')    
    print_q(quietly, '- no duplicates in indices: ' + str(len(m_prob[:,0]) == len(np.unique(m_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(m_y_check, np.where(np.isin(m_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused).to_numpy(), False, invert=True)[0]))
    print_q(quietly,  '')

    output = {
        "DoubleMLPLR": dml_plr,
        "l stacking coefs": l_stack_coef,
        "m stacking coefs": m_stack_coef,
    }
    
    return output


def irm(data, 
        y_name, 
        d_name, 
        x_name_list,  
        weight_name,  
        base_learners_g, 
        final_learner_g,
        base_learners_m, 
        final_learner_m, 
        sample_weights_on = True,
        type_g = 'reg',
        type_m = 'reg',
        cf_k = 5, 
        cv_k = 5,
        random_seed = 42,
        quietly = False):

    """
    Interactive Regression Model (IRM)

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the outcome, treatment, covariates, and sample weights.
    y_name : str
        The name of the outcome variable.
    d_name : str
        The name of the treatment variable.
    x_name_list : list
        A list of column names for the covariates.
    weight_name : str
        The name of the sample weight column.
    base_learners_g : list
        A list of stacking base learners for the nuisance function g(X).
    final_learner_g : object
        Stacking final learner for the nuisance function g(X).
    base_learners_m : list
        A list of stacking base learners for the nuisance function m(X).
    final_learner_m : object
        Stacking final learner for the nuisance function m(X).
    sample_weights_on : bool, default=True
        Whether to use sample weights.
    type_g : str, default='reg'
        The type of the g model ('reg' for regression, 'class' for classification).
    type_m : str, default='reg'
        The type of the m model ('reg' for regression, 'class' for classification).
    cf_k : int, default=5
        The number of cross-fitting folds.
    cv_k : int, default=5
        The number of cross-validation folds.
    random_seed : int, default=42
        The random seed for reproducibility.
    quietly : bool, default=False
        Whether to print progress messages.

    Returns
    -------
    result : dict
        A dictionary containing the estimated parameters and other results.

    Description
    -----------
    This function implements the Interactive Regression Model (IRM) using Double Machine Learning (DML) with Scikit-learn Stacking and sample weights. It estimates the nuisance functions g0(X) = E[Y|X,D=0], g1(X) = E[Y|X,D=1], and m(X) = E[D|X] using cross-fitting and stacked base learners, and then fits the IRM model using the estimated nuisance parameters.
    """

    # 1. Preliminaries
    
    def print_q(shhhh, message, *args):
        if shhhh == False:
            logger.info(message, *args)

    def sort_ndarray(thingy):
        if len(thingy.shape) == 1:
            sorted_thingy = np.sort(thingy)
        else:
            sorted_thingy = thingy[np.argsort(thingy[:,0])]
        return sorted_thingy

    print_q(quietly,  '')
    print_q(quietly, 'Double ML with Scikit-learn Stacking and sample weights initialised...')

    print_q(quietly,  '')
    print_q(quietly, 'model: Interactive')

    if sample_weights_on == True:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights ON')
    else:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights OFF')

    # Cross-fitting: define cross-fitting folds
    def kfold_indices(data, k):
        fold_size = len(data) // k
        indices = np.arange(fold_size*k)
        unused = np.arange(start = fold_size * k, stop = len(data)) # indices that are not allocated to any folds
        folds = []
        sampled = []
        rng = np.random.default_rng(seed=random_seed) # random number generator
        for i in range(k):
            # from the pool of indices get those that have not been sampled
            available = np.setdiff1d(ar1=indices, ar2=sampled, assume_unique=True) 
            # sample test indices from the available indices
            test_indices = sort_ndarray(rng.choice(a=available, size=fold_size, replace=False, shuffle=True))
            # sent the rest of available indices to the train set
            train_indices = sort_ndarray(np.setdiff1d(ar1=indices, ar2=test_indices, assume_unique=True))
            # append the new folds to the set of folds
            folds.append((train_indices, test_indices))
            # add the test indices to the list of indices that have been sampled
            sampled = sort_ndarray(np.concatenate((sampled, test_indices)))
        return folds, unused
    
    def kfold_indices_by_treatment(data_g0, data_g1, k):
        fold_size_g0 = len(data_g0) // k
        fold_size_g1 = len(data_g1) // k
        indices_g0 = np.arange(fold_size_g0*k)
        indices_g1 = np.arange(start = len(data_g0), stop = len(data_g0) + fold_size_g1*k)
        unused_g0 = np.arange(start = fold_size_g0 * k, stop = len(data_g0)) # indices that are not allocated to any folds
        unused_g1 = np.arange(start = len(data_g0) + fold_size_g1 * k, stop = len(data_g0) + len(data_g1)) # indices that are not allocated to any folds

        folds = []
        sampled_g0 = []
        sampled_g1 = []
        rng = np.random.default_rng(seed=random_seed) # random number generator
        for i in range(k):
            # from the pool of indices get those that have not been sampled
            available_g0 = np.setdiff1d(ar1=indices_g0, ar2=sampled_g0, assume_unique=True) 
            available_g1 = np.setdiff1d(ar1=indices_g1, ar2=sampled_g1, assume_unique=True) 
            # sample test indices from the available indices
            test_indices_g0 = sort_ndarray(rng.choice(a=available_g0, size=fold_size_g0, replace=False, shuffle=True))
            test_indices_g1 = sort_ndarray(rng.choice(a=available_g1, size=fold_size_g1, replace=False, shuffle=True))
            # sent the rest of available indices to the train set
            train_indices_g0 = sort_ndarray(np.setdiff1d(ar1=indices_g0, ar2=test_indices_g0, assume_unique=True))
            train_indices_g1 = sort_ndarray(np.setdiff1d(ar1=indices_g1, ar2=test_indices_g1, assume_unique=True))
            # append the new folds to the set of folds
            folds.append((train_indices_g0, test_indices_g0, train_indices_g1, test_indices_g1))
            # add the test indices to the list of indices that have been sampled
            sampled_g0 = sort_ndarray(np.concatenate((sampled_g0, test_indices_g0)))
            sampled_g1 = sort_ndarray(np.concatenate((sampled_g1, test_indices_g1)))
        return folds, unused_g0, unused_g1
    
    # 2.1. Predicting the g0 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g0(X) = E[Y|X,D=0] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g0 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g0 = data.loc[data[d_name] == 0].copy()[x_name_list].to_numpy()
    X_g1 = data.loc[data[d_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g0, unused_g1 = kfold_indices_by_treatment(data_g0=X_g0, data_g1=X_g1, k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g0) + len(unused_g1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g0, test_indices_g0, train_indices_g1, test_indices_g1 in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g0, y_train_g0, w_train_g0 = X[train_indices_g0], y[train_indices_g0], w[train_indices_g0]
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g0, y_train_g0, sample_weight=w_train_g0)
        else:
            model.fit(X_train_g0, y_train_g0, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g0_pred = sort_ndarray(predictions)
    g0_prob = sort_ndarray(pred_probs)
    g0_y_check = sort_ndarray(y_check)
    
    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g0_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g0_pred[:,1])/len(g0_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g0_prob[:,1])/len(g0_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 2.2. Predicting the g1 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g1(X) = E[Y|X,D=1] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g1 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g0 = data.loc[data[d_name] == 0].copy()[x_name_list].to_numpy()
    X_g1 = data.loc[data[d_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g0, unused_g1 = kfold_indices_by_treatment(data_g0=X_g0, data_g1=X_g1, k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g0) + len(unused_g1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g0, test_indices_g0, train_indices_g1, test_indices_g1 in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g1, y_train_g1, w_train_g1 = X[train_indices_g1], y[train_indices_g1], w[train_indices_g1]
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g1, y_train_g1, sample_weight=w_train_g1)
        else:
            model.fit(X_train_g1, y_train_g1, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g0,test_indices_g1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g1_pred = sort_ndarray(predictions)
    g1_prob = sort_ndarray(pred_probs)
    g1_y_check = sort_ndarray(y_check)

    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g1_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g1_pred[:,1])/len(g1_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g1_prob[:,1])/len(g1_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 3. Predicting the m model

    print_q(quietly,  '')
    print_q(quietly, 'Estimating m(X) = E[D|X] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the m model
    y = data.copy()[d_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the m model
    if type_m == 'class':
        stacking_m = StackingClassifier(estimators=base_learners_m, 
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)
    elif type_m == 'reg':
        stacking_m = StackingRegressor(estimators=base_learners_m,
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_m]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_m))

    # Get the fold indices
    fold_indices, unused_m = kfold_indices(X, k=cf_k)
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_m)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_m
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices, test_indices in fold_indices:

        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')
        
        X_train, y_train, w_train = X[train_indices], y[train_indices], w[train_indices]
        X_test, y_test, w_test = X[test_indices], y[test_indices], w[test_indices]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train, y_train, sample_weight=w_train)
        else:
            model.fit(X_train, y_train, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test) # predict
        y_pred_ind = np.column_stack((test_indices, y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_m == 'class':
            y_prob = model.predict_proba(X_test)[:,1] # predict
            y_prob_ind = np.column_stack((test_indices, y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((test_indices, y_test))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=w_test)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=w_test)
        else:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=None)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    m_pred = sort_ndarray(predictions)
    m_prob = sort_ndarray(pred_probs)
    m_y_check = sort_ndarray(y_check)

    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    m_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_m == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_m == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(m_pred[:,1])/len(m_pred[:,1]))
    if type_m == 'class':
        print_q(quietly, "Mean predicted probability:", sum(m_prob[:,1])/len(m_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 4. Double ML with the external predictions

    print_q(quietly,  '')
    print_q(quietly, 'Estimating the PLR model with external predictions...')

    unused = sort_ndarray(np.concatenate((unused_g0, unused_g1, unused_m)))

    if type_g == 'class':
        ml_g0_hat_w = np.delete(g0_prob, np.where(np.isin(g0_prob[:,0], unused)), axis=0)[:,1]
        ml_g1_hat_w = np.delete(g1_prob, np.where(np.isin(g1_prob[:,0], unused)), axis=0)[:,1]
    elif type_g == 'reg':
        ml_g0_hat_w = np.delete(g0_pred, np.where(np.isin(g0_pred[:,0], unused)), axis=0)[:,1]
        ml_g1_hat_w = np.delete(g1_pred, np.where(np.isin(g1_pred[:,0], unused)), axis=0)[:,1]

    if type_m == 'class':
        ml_m_hat_w = np.delete(m_prob, np.where(np.isin(m_prob[:,0], unused)), axis=0)[:,1]
    elif type_m == 'reg':
        ml_m_hat_w = np.delete(m_pred, np.where(np.isin(m_pred[:,0], unused)), axis=0)[:,1]

    pred_dict_w = {d_name: {
        "ml_g0": ml_g0_hat_w.reshape(-1, 1),
        "ml_g1": ml_g1_hat_w.reshape(-1, 1),
        "ml_m": ml_m_hat_w.reshape(-1, 1),
        }
    }

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'D = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))

    data_dml_base = dml.DoubleMLData(data.drop(unused),
                                    y_col=y_name,
                                    d_cols=d_name,
                                    x_cols=x_name_list)
        
    print_q(quietly,  '')
    print_q(quietly, 'DoubleMLData (data-backend of DoubleML) for basic model')
    print_q(quietly, '-------------------------------------------------------')
    print_q(quietly, str(len(unused)) + ' unused observations: ' + str(unused))
    print_q(quietly, data_dml_base)
    print_q(quietly,  '')

    dml_irm = dml.DoubleMLIRM(data_dml_base,
                            ml_g = dml.utils.DMLDummyRegressor(),
                            ml_m = dml.utils.DMLDummyClassifier())

    dml_irm.fit(external_predictions=pred_dict_w)

    print_q(quietly, 'DoubleMLPLR model estimation results')
    print_q(quietly, '-----------------------------------')
    print_q(quietly, dml_irm.summary)
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    print_q(quietly,  '')
    print_q(quietly, 'Code checks')
    print_q(quietly, '-----------')
    print_q(quietly, 'The g0 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g0_prob[:,0]) == len(np.unique(g0_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g0_y_check, np.where(np.isin(g0_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The g1 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g1_prob[:,0]) == len(np.unique(g1_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g1_y_check, np.where(np.isin(g1_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The m model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(m_prob[:,0]) == len(np.unique(m_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(m_y_check, np.where(np.isin(m_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[d_name].drop(unused), False, invert=True)[0]))
    print_q(quietly,  '')

    output = {
        "DoubleMLIRM": dml_irm,
        "g1 stacking coefs": g0_stack_coef,
        "g0 stacking coefs": g1_stack_coef,
        "m stacking coefs": m_stack_coef,
    }
    
    return output


def DiDcs(data, 
        y_name, 
        d_name,
        t_name, 
        x_name_list,  
        weight_name,  
        base_learners_g, 
        final_learner_g,
        base_learners_m, 
        final_learner_m, 
        sample_weights_on = True,
        type_g = 'reg',
        type_m = 'reg',
        cf_k = 5, 
        cv_k = 5,
        random_seed = 42,
        quietly = False):

    """
    Difference-in-Differences (DiD) with repeated cross-section data

    Parameters
    ----------
    data : pandas.DataFrame
        The input data containing the outcome, treatment, time, covariates, and sample weights.
    y_name : str
        The name of the outcome variable.
    d_name : str
        The name of the treatment variable.
    t_name : str
        The name of the time variable.
    x_name_list : list of str
        A list of column names for the covariates.
    weight_name : str
        The name of the sample weights column.
    base_learners_g : list of tuples
        A list of stacking base learners for the nuisance function g(X).
    final_learner_g : estimator
        Stacking final estimator for the nuisance function g(X).
    base_learners_m : list of tuples
        A list of stacking base learners for the nuisance function m(X).
    final_learner_m : estimator
        Stacking final estimator for the nuisance function m(X).
    sample_weights_on : bool, optional
        Whether to use sample weights.
    type_g : str, optional
        The type of the nuisance function g(X) ('reg' for regression, 'class' for classification).
    type_m : str, optional
        The type of the nuisance function m(X) ('reg' for regression, 'class' for classification).
    cf_k : int, optional
        The number of folds for cross-fitting.
    cv_k : int, optional
        The number of folds for cross-validation.
    random_seed : int, optional
        The random seed for reproducibility.
    quietly : bool, optional
        Whether to suppress output messages.

    Returns
    -------
    dict
        A dictionary containing the estimated parameters and other results.

    Description
    -----------
    This function implements a Difference-in-Differences (DiD) model with repeated cross-section data using Double Machine Learning (DML) with Scikit-learn stacking and sample weights. It estimates the nuisance functions g_d0_t0(X), g_d0_t1(X), g_d1_t0(X), g_d1_t1(X), and m(X) using cross-fitting and stacked base learners, and then fits the DiD model using the estimated nuisance parameters.
    """

    # 1. Preliminaries
    
    def print_q(shhhh, message, *args):
        if shhhh == False:
            logger.info(message, *args)

    def sort_ndarray(thingy):
        if len(thingy.shape) == 1:
            sorted_thingy = np.sort(thingy)
        else:
            sorted_thingy = thingy[np.argsort(thingy[:,0])]
        return sorted_thingy

    print_q(quietly,  '')
    print_q(quietly, 'Double ML with Scikit-learn Stacking and sample weights initialised...')

    print_q(quietly,  '')
    print_q(quietly, 'model: DiD with repeated CS')

    if sample_weights_on == True:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights ON')
    else:
        print_q(quietly,  '')
        print_q(quietly, 'Sample weights OFF')

    # Cross-fitting: define cross-fitting folds
    def kfold_indices(data, k):
        fold_size = len(data) // k
        indices = np.arange(fold_size*k)
        unused = np.arange(start = fold_size * k, stop = len(data)) # indices that are not allocated to any folds
        folds = []
        sampled = []
        rng = np.random.default_rng(seed=random_seed) # random number generator
        for i in range(k):
            # from the pool of indices get those that have not been sampled
            available = np.setdiff1d(ar1=indices, ar2=sampled, assume_unique=True) 
            # sample test indices from the available indices
            test_indices = sort_ndarray(rng.choice(a=available, size=fold_size, replace=False, shuffle=True))
            # sent the rest of available indices to the train set
            train_indices = sort_ndarray(np.setdiff1d(ar1=indices, ar2=test_indices, assume_unique=True))
            # append the new folds to the set of folds
            folds.append((train_indices, test_indices))
            # add the test indices to the list of indices that have been sampled
            sampled = sort_ndarray(np.concatenate((sampled, test_indices)))
        return folds, unused
    
    def kfold_indices_by_treatment(data_g_d0_t0, data_g_d0_t1, data_g_d1_t0, data_g_d1_t1, k):
        fold_size_g_d0_t0 = len(data_g_d0_t0) // k
        fold_size_g_d0_t1 = len(data_g_d0_t1) // k
        fold_size_g_d1_t0 = len(data_g_d1_t0) // k
        fold_size_g_d1_t1 = len(data_g_d1_t1) // k
        
        indices_g_d0_t0 = np.arange(fold_size_g_d0_t0*k)
        indices_g_d0_t1 = np.arange(start = len(data_g_d0_t0), stop = len(data_g_d0_t0) + fold_size_g_d0_t1*k)
        indices_g_d1_t0 = np.arange(start = len(data_g_d0_t0) + len(data_g_d0_t1), stop = len(data_g_d0_t0) + len(data_g_d0_t1) + fold_size_g_d1_t0*k)
        indices_g_d1_t1 = np.arange(start = len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0), stop = len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + fold_size_g_d1_t1*k)
        
        unused_g_d0_t0 = np.arange(start = fold_size_g_d0_t0 * k, stop = len(data_g_d0_t0)) # indices that are not allocated to any folds
        unused_g_d0_t1 = np.arange(start = len(data_g_d0_t0) + fold_size_g_d0_t1 * k, stop = len(data_g_d0_t0) + len(data_g_d0_t1)) # indices that are not allocated to any folds
        unused_g_d1_t0 = np.arange(start = len(data_g_d0_t0) + len(data_g_d0_t1) + fold_size_g_d1_t0 * k, stop = len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0)) # indices that are not allocated to any folds
        unused_g_d1_t1 = np.arange(start = len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + fold_size_g_d1_t1 * k, stop = len(data_g_d0_t0) + len(data_g_d0_t1) + len(data_g_d1_t0) + len(data_g_d1_t1)) # indices that are not allocated to any folds

        folds = []
        sampled_g_d0_t0 = []
        sampled_g_d0_t1 = []
        sampled_g_d1_t0 = []
        sampled_g_d1_t1 = []
        rng = np.random.default_rng(seed=random_seed) # random number generator
        for i in range(k):
            # from the pool of indices get those that have not been sampled
            available_g_d0_t0 = np.setdiff1d(ar1=indices_g_d0_t0, ar2=sampled_g_d0_t0, assume_unique=True) 
            available_g_d0_t1 = np.setdiff1d(ar1=indices_g_d0_t1, ar2=sampled_g_d0_t1, assume_unique=True) 
            available_g_d1_t0 = np.setdiff1d(ar1=indices_g_d1_t0, ar2=sampled_g_d1_t0, assume_unique=True)
            available_g_d1_t1 = np.setdiff1d(ar1=indices_g_d1_t1, ar2=sampled_g_d1_t1, assume_unique=True)
            # sample test indices from the available indices
            test_indices_g_d0_t0 = sort_ndarray(rng.choice(a=available_g_d0_t0, size=fold_size_g_d0_t0, replace=False, shuffle=True))
            test_indices_g_d0_t1 = sort_ndarray(rng.choice(a=available_g_d0_t1, size=fold_size_g_d0_t1, replace=False, shuffle=True))
            test_indices_g_d1_t0 = sort_ndarray(rng.choice(a=available_g_d1_t0, size=fold_size_g_d1_t0, replace=False, shuffle=True))
            test_indices_g_d1_t1 = sort_ndarray(rng.choice(a=available_g_d1_t1, size=fold_size_g_d1_t1, replace=False, shuffle=True))

            # sent the rest of available indices to the train set
            train_indices_g_d0_t0 = sort_ndarray(np.setdiff1d(ar1=indices_g_d0_t0, ar2=test_indices_g_d0_t0, assume_unique=True))
            train_indices_g_d0_t1 = sort_ndarray(np.setdiff1d(ar1=indices_g_d0_t1, ar2=test_indices_g_d0_t1, assume_unique=True))
            train_indices_g_d1_t0 = sort_ndarray(np.setdiff1d(ar1=indices_g_d1_t0, ar2=test_indices_g_d1_t0, assume_unique=True))
            train_indices_g_d1_t1 = sort_ndarray(np.setdiff1d(ar1=indices_g_d1_t1, ar2=test_indices_g_d1_t1, assume_unique=True))
            # append the new folds to the set of folds
            folds.append((train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1))
            # add the test indices to the list of indices that have been sampled
            sampled_g_d0_t0 = sort_ndarray(np.concatenate((sampled_g_d0_t0, test_indices_g_d0_t0)))
            sampled_g_d0_t1 = sort_ndarray(np.concatenate((sampled_g_d0_t1, test_indices_g_d0_t1)))
            sampled_g_d1_t0 = sort_ndarray(np.concatenate((sampled_g_d1_t0, test_indices_g_d1_t0)))
            sampled_g_d1_t1 = sort_ndarray(np.concatenate((sampled_g_d1_t1, test_indices_g_d1_t1)))
        return folds, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1

    # 2.1. Predicting the g_d0_t0 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g_d0_t0(X) = E[Y|X,D=0,T=0] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g_d0_t0 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g_d0_t0 = data.loc[data[d_name] == 0].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d0_t1 = data.loc[data[d_name] == 0].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    X_g_d1_t0 = data.loc[data[d_name] == 1].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d1_t1 = data.loc[data[d_name] == 1].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1 = kfold_indices_by_treatment(data_g_d0_t0=X_g_d0_t0,
                                                                                                              data_g_d0_t1=X_g_d0_t1,
                                                                                                              data_g_d1_t0=X_g_d1_t0,
                                                                                                              data_g_d1_t1=X_g_d1_t1,
                                                                                                              k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g_d0_t0) + len(unused_g_d0_t1) + len(unused_g_d1_t0) + len(unused_g_d1_t1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1  in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g_d0_t0, y_train_g_d0_t0, w_train_g_d0_t0 = X[train_indices_g_d0_t0], y[train_indices_g_d0_t0], w[train_indices_g_d0_t0]
        
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g_d0_t0, y_train_g_d0_t0, sample_weight=w_train_g_d0_t0)
        else:
            model.fit(X_train_g_d0_t0, y_train_g_d0_t0, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                   test_indices_g_d0_t1,
                                                                   test_indices_g_d1_t0,
                                                                   test_indices_g_d1_t1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                       test_indices_g_d0_t1, 
                                                                       test_indices_g_d1_t0,
                                                                       test_indices_g_d1_t1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                              test_indices_g_d0_t1,
                                                              test_indices_g_d1_t0,
                                                              test_indices_g_d1_t1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g_d0_t0_pred = sort_ndarray(predictions)
    g_d0_t0_prob = sort_ndarray(pred_probs)
    g_d0_t0_y_check = sort_ndarray(y_check)
    
    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g_d0_t0_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g_d0_t0_pred[:,1])/len(g_d0_t0_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g_d0_t0_prob[:,1])/len(g_d0_t0_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 2.2. Predicting the g_d0_t1 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g_d0_t1(X) = E[Y|X,D=0,T=1] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g_d0_t1 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g_d0_t0 = data.loc[data[d_name] == 0].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d0_t1 = data.loc[data[d_name] == 0].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    X_g_d1_t0 = data.loc[data[d_name] == 1].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d1_t1 = data.loc[data[d_name] == 1].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1 = kfold_indices_by_treatment(data_g_d0_t0=X_g_d0_t0,
                                                                                                              data_g_d0_t1=X_g_d0_t1,
                                                                                                              data_g_d1_t0=X_g_d1_t0,
                                                                                                              data_g_d1_t1=X_g_d1_t1,
                                                                                                              k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g_d0_t0) + len(unused_g_d0_t1) + len(unused_g_d1_t0) + len(unused_g_d1_t1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1  in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g_d0_t1, y_train_g_d0_t1, w_train_g_d0_t1 = X[train_indices_g_d0_t1], y[train_indices_g_d0_t1], w[train_indices_g_d0_t1]
        
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g_d0_t1, y_train_g_d0_t1, sample_weight=w_train_g_d0_t1)
        else:
            model.fit(X_train_g_d0_t1, y_train_g_d0_t1, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                   test_indices_g_d0_t1,
                                                                   test_indices_g_d1_t0,
                                                                   test_indices_g_d1_t1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                       test_indices_g_d0_t1, 
                                                                       test_indices_g_d1_t0,
                                                                       test_indices_g_d1_t1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                              test_indices_g_d0_t1,
                                                              test_indices_g_d1_t0,
                                                              test_indices_g_d1_t1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g_d0_t1_pred = sort_ndarray(predictions)
    g_d0_t1_prob = sort_ndarray(pred_probs)
    g_d0_t1_y_check = sort_ndarray(y_check)
    
    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g_d0_t1_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g_d0_t1_pred[:,1])/len(g_d0_t1_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g_d0_t1_prob[:,1])/len(g_d0_t1_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 2.3. Predicting the g_d1_t0 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g_d1_t0(X) = E[Y|X,D=1,T=0] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g_d1_t0 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g_d0_t0 = data.loc[data[d_name] == 0].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d0_t1 = data.loc[data[d_name] == 0].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    X_g_d1_t0 = data.loc[data[d_name] == 1].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d1_t1 = data.loc[data[d_name] == 1].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1 = kfold_indices_by_treatment(data_g_d0_t0=X_g_d0_t0,
                                                                                                              data_g_d0_t1=X_g_d0_t1,
                                                                                                              data_g_d1_t0=X_g_d1_t0,
                                                                                                              data_g_d1_t1=X_g_d1_t1,
                                                                                                              k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g_d0_t0) + len(unused_g_d0_t1) + len(unused_g_d1_t0) + len(unused_g_d1_t1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1  in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g_d1_t0, y_train_g_d1_t0, w_train_g_d1_t0 = X[train_indices_g_d1_t0], y[train_indices_g_d1_t0], w[train_indices_g_d1_t0]
        
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g_d1_t0, y_train_g_d1_t0, sample_weight=w_train_g_d1_t0)
        else:
            model.fit(X_train_g_d1_t0, y_train_g_d1_t0, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                   test_indices_g_d0_t1,
                                                                   test_indices_g_d1_t0,
                                                                   test_indices_g_d1_t1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                       test_indices_g_d0_t1, 
                                                                       test_indices_g_d1_t0,
                                                                       test_indices_g_d1_t1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                              test_indices_g_d0_t1,
                                                              test_indices_g_d1_t0,
                                                              test_indices_g_d1_t1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g_d1_t0_pred = sort_ndarray(predictions)
    g_d1_t0_prob = sort_ndarray(pred_probs)
    g_d1_t0_y_check = sort_ndarray(y_check)
    
    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g_d1_t0_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g_d1_t0_pred[:,1])/len(g_d1_t0_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g_d1_t0_prob[:,1])/len(g_d1_t0_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))
    
    # 2.4. Predicting the g_d1_t1 model
    print_q(quietly,  '')
    print_q(quietly, 'Estimating g_d1_t1(X) = E[Y|X,D=1,T=1] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the g_d1_t1 model
    y = data.copy()[y_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    X_g_d0_t0 = data.loc[data[d_name] == 0].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d0_t1 = data.loc[data[d_name] == 0].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    X_g_d1_t0 = data.loc[data[d_name] == 1].loc[data[t_name] == 0].copy()[x_name_list].to_numpy()
    X_g_d1_t1 = data.loc[data[d_name] == 1].loc[data[t_name] == 1].copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'd = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the g model
    if type_g == 'class':
        stacking_g = StackingClassifier(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)
    elif type_g == 'reg':
        stacking_g = StackingRegressor(estimators=base_learners_g, 
                                    final_estimator=final_learner_g, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_g]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_g))

    # Get the fold indices
    fold_indices, unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1 = kfold_indices_by_treatment(data_g_d0_t0=X_g_d0_t0,
                                                                                                              data_g_d0_t1=X_g_d0_t1,
                                                                                                              data_g_d1_t0=X_g_d1_t0,
                                                                                                              data_g_d1_t1=X_g_d1_t1,
                                                                                                              k=cf_k)
    
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_g_d0_t0) + len(unused_g_d0_t1) + len(unused_g_d1_t0) + len(unused_g_d1_t1)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_g
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices_g_d0_t0, test_indices_g_d0_t0, train_indices_g_d0_t1, test_indices_g_d0_t1, train_indices_g_d1_t0, test_indices_g_d1_t0, train_indices_g_d1_t1, test_indices_g_d1_t1  in fold_indices:
        
        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')

        X_train_g_d1_t1, y_train_g_d1_t1, w_train_g_d1_t1 = X[train_indices_g_d1_t1], y[train_indices_g_d1_t1], w[train_indices_g_d1_t1]
        
        X_test_concat = X[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        y_test_concat = y[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        w_test_concat = w[sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                       test_indices_g_d0_t1,
                                                       test_indices_g_d1_t0,
                                                       test_indices_g_d1_t1)))]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train_g_d1_t1, y_train_g_d1_t1, sample_weight=w_train_g_d1_t1)
        else:
            model.fit(X_train_g_d1_t1, y_train_g_d1_t1, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test_concat) # predict
        y_pred_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                   test_indices_g_d0_t1,
                                                                   test_indices_g_d1_t0,
                                                                   test_indices_g_d1_t1))), y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_g == 'class':
            y_prob = model.predict_proba(X_test_concat)[:,1] # predict
            y_prob_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                                       test_indices_g_d0_t1, 
                                                                       test_indices_g_d1_t0,
                                                                       test_indices_g_d1_t1))), y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((sort_ndarray(np.concatenate((test_indices_g_d0_t0,
                                                              test_indices_g_d0_t1,
                                                              test_indices_g_d1_t0,
                                                              test_indices_g_d1_t1))), y_test_concat))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=w_test_concat)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=w_test_concat)
        else:
            if type_g == 'class':
                fold_score = accuracy_score(y_test_concat, y_pred, sample_weight=None)
            elif type_g == 'reg':
                fold_score = mean_squared_error(y_test_concat, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    g_d1_t1_pred = sort_ndarray(predictions)
    g_d1_t1_prob = sort_ndarray(pred_probs)
    g_d1_t1_y_check = sort_ndarray(y_check)
    
    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    g_d1_t1_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_g == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_g == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(g_d1_t1_pred[:,1])/len(g_d1_t1_pred[:,1]))
    if type_g == 'class':
        print_q(quietly, "Mean predicted probability:", sum(g_d1_t1_prob[:,1])/len(g_d1_t1_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 3. Predicting the m model

    print_q(quietly,  '')
    print_q(quietly, 'Estimating m(X) = E[D|X] nuisance function')
    print_q(quietly, '------------------------------------------')

    # Define the m model
    y = data.copy()[d_name].to_numpy()
    X = data.copy()[x_name_list].to_numpy()
    w = data.copy()[weight_name].to_numpy()

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))
    print_q(quietly, 'w = ' + str(weight_name))

    # Stacking for the m model
    if type_m == 'class':
        stacking_m = StackingClassifier(estimators=base_learners_m, 
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)
    elif type_m == 'reg':
        stacking_m = StackingRegressor(estimators=base_learners_m,
                                    final_estimator=final_learner_m, 
                                    cv=cv_k)

    print_q(quietly,  '')
    print_q(quietly, 'Base learners: ' + str([x[0] for x in base_learners_m]))
    print_q(quietly, 'Final estimator: ' + str(final_learner_m))

    # Get the fold indices
    fold_indices, unused_m = kfold_indices(X, k=cf_k)
    print_q(quietly,  '')
    print_q(quietly, 'Splitting the sample into ' + str(cf_k) + ' folds')
    print_q(quietly, 'Number of redundant observations: ' + str(len(unused_m)))

    # Initialize a list to store the evaluation scores
    scores = []
    stack_coef = []
    predictions = np.empty((0,2))
    pred_probs = np.empty((0,2))
    y_check = np.empty((0,2))

    # Iterate through each fold
    model = stacking_m
    fold_n = 0
    print_q(quietly,  '')
    print_q(quietly, 'cross-fitting...')
    for train_indices, test_indices in fold_indices:

        fold_n += 1
        print_q(quietly,  'fold ' + str(fold_n) + '/' + str(cf_k) + '...')
        
        X_train, y_train, w_train = X[train_indices], y[train_indices], w[train_indices]
        X_test, y_test, w_test = X[test_indices], y[test_indices], w[test_indices]
        
        # Train the model on the training data
        if sample_weights_on == True:
            model.fit(X_train, y_train, sample_weight=w_train)
        else:
            model.fit(X_train, y_train, sample_weight=None)
        
        # Predictions
        y_pred = model.predict(X_test) # predict
        y_pred_ind = np.column_stack((test_indices, y_pred)) # index
        predictions = sort_ndarray(np.concatenate((predictions, y_pred_ind))) # append to the list
        
        # Predicted probability (classification only)
        if type_m == 'class':
            y_prob = model.predict_proba(X_test)[:,1] # predict
            y_prob_ind = np.column_stack((test_indices, y_prob)) # index
            pred_probs = sort_ndarray(np.concatenate((pred_probs, y_prob_ind))) # append to the list

        # Test: same procedure as with predictions but with the data 
        y_ind = np.column_stack((test_indices, y_test))
        y_check = sort_ndarray(np.concatenate((y_check, y_ind)))
                    
        # Calculate the accuracy score for this fold
        if sample_weights_on == True:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=w_test)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=w_test)
        else:
            if type_m == 'class':
                fold_score = accuracy_score(y_test, y_pred, sample_weight=None)
            elif type_m == 'reg':
                fold_score = mean_squared_error(y_test, y_pred, sample_weight=None)
        
        # Append the fold score to the list of scores
        scores.append(fold_score)

        # Append the final estimator coefficients
        stack_coef.append((model.final_estimator_.intercept_, model.final_estimator_.coef_))

    m_pred = sort_ndarray(predictions)
    m_prob = sort_ndarray(pred_probs)
    m_y_check = sort_ndarray(y_check)

    # Calculate the mean accuracy across all folds
    mean_accuracy = np.mean(scores)
    m_stack_coef = stack_coef
    print_q(quietly, "K-Fold Cross-Validation Scores:", scores)
    if type_m == 'reg':
        print_q(quietly, "Average MSE:", mean_accuracy)
    if type_m == 'class':
        print_q(quietly, "Average accuracy:", mean_accuracy)
    print_q(quietly, "Mean prediction:", sum(m_pred[:,1])/len(m_pred[:,1]))
    if type_m == 'class':
        print_q(quietly, "Mean predicted probability:", sum(m_prob[:,1])/len(m_prob[:,1]))
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    # 4. Double ML with the external predictions

    print_q(quietly,  '')
    print_q(quietly, 'Estimating the PLR model with external predictions...')

    unused = sort_ndarray(np.concatenate((unused_g_d0_t0, unused_g_d0_t1, unused_g_d1_t0, unused_g_d1_t1, unused_m)))

    if type_g == 'class':
        ml_g_d0_t0_hat_w = np.delete(g_d0_t0_prob, np.where(np.isin(g_d0_t0_prob[:,0], unused)), axis=0)[:,1]
        ml_g_d0_t1_hat_w = np.delete(g_d0_t1_prob, np.where(np.isin(g_d0_t1_prob[:,0], unused)), axis=0)[:,1]
        ml_g_d1_t0_hat_w = np.delete(g_d1_t0_prob, np.where(np.isin(g_d1_t0_prob[:,0], unused)), axis=0)[:,1]
        ml_g_d1_t1_hat_w = np.delete(g_d1_t1_prob, np.where(np.isin(g_d1_t1_prob[:,0], unused)), axis=0)[:,1]
    elif type_g == 'reg':
        ml_g_d0_t0_hat_w = np.delete(g_d0_t0_pred, np.where(np.isin(g_d0_t0_pred[:,0], unused)), axis=0)[:,1]
        ml_g_d0_t1_hat_w = np.delete(g_d0_t1_pred, np.where(np.isin(g_d0_t1_pred[:,0], unused)), axis=0)[:,1]
        ml_g_d1_t0_hat_w = np.delete(g_d1_t0_pred, np.where(np.isin(g_d1_t0_pred[:,0], unused)), axis=0)[:,1]
        ml_g_d1_t1_hat_w = np.delete(g_d1_t1_pred, np.where(np.isin(g_d1_t1_pred[:,0], unused)), axis=0)[:,1]

    if type_m == 'class':
        ml_m_hat_w = np.delete(m_prob, np.where(np.isin(m_prob[:,0], unused)), axis=0)[:,1]
    elif type_m == 'reg':
        ml_m_hat_w = np.delete(m_pred, np.where(np.isin(m_pred[:,0], unused)), axis=0)[:,1]

    pred_dict_w = {d_name: {
        "ml_g_d0_t0": ml_g_d0_t0_hat_w.reshape(-1, 1),
        "ml_g_d0_t1": ml_g_d0_t1_hat_w.reshape(-1, 1),
        "ml_g_d1_t0": ml_g_d1_t0_hat_w.reshape(-1, 1),
        "ml_g_d1_t1": ml_g_d1_t1_hat_w.reshape(-1, 1),
        "ml_m": ml_m_hat_w.reshape(-1, 1),
        }
    }

    print_q(quietly,  '')
    print_q(quietly, 'y = ' + str(y_name))
    print_q(quietly, 'D = ' + str(d_name))
    print_q(quietly, 'X = ' + str(x_name_list))

    data_dml_base = dml.DoubleMLDIDData(data.drop(unused),
                                    y_col=y_name,
                                    d_cols=d_name,
                                    t_col=t_name,
                                    x_cols=x_name_list)
        
    print_q(quietly,  '')
    print_q(quietly, 'DoubleMLData (data-backend of DoubleML) for basic model')
    print_q(quietly, '-------------------------------------------------------')
    print_q(quietly, str(len(unused)) + ' unused observations: ' + str(unused))
    print_q(quietly, data_dml_base)
    print_q(quietly,  '')

    dml_irm = dml.DoubleMLDIDCS(data_dml_base,
                            ml_g = dml.utils.DMLDummyRegressor(),
                            ml_m = dml.utils.DMLDummyClassifier())

    dml_irm.fit(external_predictions=pred_dict_w)

    print_q(quietly, 'DoubleMLDIDCS model estimation results')
    print_q(quietly, '-----------------------------------')
    print_q(quietly, dml_irm.summary)
    print_q(quietly, 'Sample weights on: ' + str(sample_weights_on))

    print_q(quietly,  '')
    print_q(quietly, 'Code checks')
    print_q(quietly, '-----------')
    print_q(quietly, 'The g_d0_t0 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g_d0_t0_prob[:,0]) == len(np.unique(g_d0_t0_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g_d0_t0_y_check, np.where(np.isin(g_d0_t0_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The g_d0_t1 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g_d0_t1_prob[:,0]) == len(np.unique(g_d0_t1_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g_d0_t1_y_check, np.where(np.isin(g_d0_t1_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The g_d1_t0 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g_d1_t0_prob[:,0]) == len(np.unique(g_d1_t0_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g_d1_t0_y_check, np.where(np.isin(g_d1_t0_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The g_d1_t1 model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(g_d1_t1_prob[:,0]) == len(np.unique(g_d1_t1_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(g_d1_t1_y_check, np.where(np.isin(g_d1_t1_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[y_name].drop(unused), False, invert=True)[0]))
    print_q(quietly, 'The m model:')
    print_q(quietly, '- no duplicates in indices: ' + str(len(m_prob[:,0]) == len(np.unique(m_prob[:,0]))))
    print_q(quietly, '- predictions are sorted correctly: ' + str(np.isin(np.delete(m_y_check, np.where(np.isin(m_y_check[:,0], unused)), axis=0)[:,1].astype(float) == data[d_name].drop(unused), False, invert=True)[0]))
    print_q(quietly,  '')

    output = {
        "DoubleMLIRM": dml_irm,
        "g_d0_t0 stacking coefs": g_d0_t0_stack_coef,
        "g_d0_t1 stacking coefs": g_d0_t1_stack_coef,
        "g_d1_t0 stacking coefs": g_d1_t0_stack_coef,
        "g_d1_t1 stacking coefs": g_d1_t1_stack_coef,
        "m stacking coefs": m_stack_coef,
    }
    
    return output
