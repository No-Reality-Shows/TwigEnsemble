import pandas as pd
import numpy as np
import os
import re
import time
#set working directory

import warnings
#filter warnings - mostly for plotting
warnings.filterwarnings("ignore")

#import plotting_functions as plots 

pd.set_option('display.float_format', '{:.4f}'.format)

#for model
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.utils.validation import check_X_y, check_array, check_is_fitted
from sklearn.utils.multiclass import unique_labels
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn import metrics
from sklearn.feature_selection import f_regression
from sklearn.tree import _tree
import uuid

##############################################################################
#model class
##############################################################################

class TwigEnsembleRegressor(BaseEstimator, RegressorMixin):
    
    ##########################################################################
    #inititate classifier
    ##########################################################################
    
    def __init__(self, 
                 min_iter=200,
                 max_iter=1000, 
                 n_iter_no_change=100,
                 n_twigs=100,
                 rule_scoring_param = metrics.mean_absolute_percentage_error,
                 scoring_param = metrics.r2_score,
                 max_batch_size=1000,
                 max_batch_features=0.25,
                 keep_threshold=0.05,
                 prune_method='dumb',
                 verbose = 0):
        
        self.min_iter = min_iter
        self.max_iter = max_iter
        self.n_iter_no_change = n_iter_no_change
        self.n_twigs = n_twigs
        self.rule_scoring_param = rule_scoring_param
        self.scoring_param = scoring_param
        self.max_batch_size = max_batch_size
        self.max_batch_features = max_batch_features
        self.verbose = verbose
        self.keep_threshold = keep_threshold
        self.prune_method = prune_method
        # self.best_scores_ = {}
        # self.logic_models_ = {}
        
    ##########################################################################
    #required param functions
    ##########################################################################
    def get_params(self, deep=True):
        return {
            'min_iter': self.min_iter,
            'max_iter': self.max_iter,
            'n_iter_no_change': self.n_iter_no_change,
            'n_twigs': self.n_twigs,
            'rule_scoring_param': self.rule_scoring_param,
            'scoring_param': self.scoring_param,
            'max_batch_size': self.max_batch_size,
            'max_batch_features': self.max_batch_features,
            'verbose': self.verbose,
            'keep_threshold': self.keep_threshold,
            'prune_method': self.prune_method,
        }

    def set_params(self, **params):
        for param, value in params.items():
            setattr(self, param, value)
        return self
        
    ##########################################################################
    #function to take sample
    ##########################################################################

    def get_sample(self, X, y, feature_names):
        
        take_sample = True
        while take_sample:
            #get sample and feature sample size
            sample_size = np.random.randint(64,self.max_batch_size,1)
            feat_sample_size = np.random.randint(1, np.ceil(X.shape[1] * self.max_batch_features)+1,1)
            #take sample
            sample = np.random.randint(X.shape[0], size=sample_size[0])
            feat_sample = np.unique(np.random.randint(X.shape[1], size=feat_sample_size[0]))
            #subset input data
            X_batch = X[sample][:,feat_sample]
            y_batch = y[sample]
            feature_names_batch = np.array(feature_names)[feat_sample]
            #set take sample to False if more than 1 class
            take_sample = False if len(np.unique(y_batch)) > 1 else True
            
        return (X_batch, y_batch, feature_names_batch, feat_sample)
    
    ##########################################################################
    #function to get rules from decision tree
    ##########################################################################

    def get_rules(self, tree, feature_names_batch, feature_names_batch_indicies, name_prefix = ''):
        
        #feature_indicies = get_feature_intersection(feature_names_batch, feature_names)
        feature_names_str = feature_names_batch
        feature_names = np.arange(feature_names_batch.size)
        
        tree_ = tree.tree_
        feature_name = [
            feature_names[i] if i != _tree.TREE_UNDEFINED else "undefined!"
            for i in tree_.feature
        ]
    
        paths = []
        path = []
        rule = {}
        
        def recurse(node, path, paths):
            
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                name = feature_name[node]
                threshold = tree_.threshold[node]
                p1, p2 = list(path), list(path)
                p1 += [f"({name} <= {np.round(threshold, 3)})"]
                recurse(tree_.children_left[node], p1, paths)
                p2 += [f"({name} > {np.round(threshold, 3)})"]
                recurse(tree_.children_right[node], p2, paths)
            else:
                path += [(tree_.value[node], tree_.n_node_samples[node])]
                paths += [path]
                
        recurse(0, path, paths)
        
        # sort by samples count
        samples_count = [p[-1][1] for p in paths]
        ii = list(np.argsort(samples_count))
        paths = [paths[i] for i in reversed(ii)]
              
        rules = []
        counter = 0
        try:
            if len(paths) > 1:
                for path in paths:
                    rule = {'name': name_prefix + '_' + str(counter)}
                    counter += 1
                    rule_logic = ""
                    rule_logic_legible = ""
                    for p in path[:-1]:
                        if rule_logic != "":
                            rule_logic += " & "
                            rule_logic_legible += " & "
                        p_int = int(re.search('[0-9]+',re.match('^\([0-9]+ ',str(p)).group(0)).group(0))
                        rule_logic += re.sub('(?<![<>=]) ',"] ",re.sub("^\(","(X[:,",str(p)))
                        replacement = "(X['" + feature_names_str[p_int]
                        rule_logic_legible += re.sub('(?<![<>=]) ',"'] ",re.sub("^\([0-9]+",replacement,str(p)))
                    rule['logic'] = rule_logic
                    rule['logic_legible'] = rule_logic_legible
                    rule['score'] = path[-1][0][0]
                    #rule['support'] = path[-1][1]
                    rule['input_features'] = feature_names_str
                    rule['input_feature_indicies'] = feature_names_batch_indicies
                    rules += [rule]
        except:
            rules += []
                
        return np.array(rules)
    
    ##########################################################################
    #function to create decision tree
    ##########################################################################
    
    def fit_tree(self, X, y):
        
        #parameter grid
        param_grid = {'criterion':np.random.choice(['squared_error', 'absolute_error'], 1),
                      'splitter':np.random.choice(['random', 'best'], 1),
                      'max_depth': np.random.choice([1,2,3,4,5], p=[0.25,0.35,0.25,0.1,0.05], size=1)
                    }
        
        #scoring param
        scoring_param = np.random.choice(['neg_mean_absolute_error', 'neg_median_absolute_error', 'neg_mean_absolute_percentage_error', 'max_error'], 1)[0]
    
        #gridsearch
        grid_search = GridSearchCV(DecisionTreeRegressor(), param_grid, cv=3, scoring = scoring_param, verbose=0, n_jobs = -1)		
    
        #train model
        grid_search.fit(X, y)
        
        return grid_search.best_estimator_
    
    ##########################################################################
    #function to apply individual rule
    ##########################################################################
    
    #old
    # def apply_logic(self, rule_dict, X, score=1, default=0):
        
    #         #set condition list
    #         condlist = [eval(rule_dict['logic'], {'X':X[:,rule_dict['input_feature_indicies']]})]
            
    #         #set choice list
    #         choicelist = [score]
             
    #         #apply logic
    #         out = np.select(condlist, choicelist, default=default)
            
    #         return out
    
    #new
    def apply_logic(self, X, rule_dict):
        
        check_is_fitted(self, "is_fitted_")
        
        out = np.where(eval(rule_dict['logic'], {'X':X[:,rule_dict['input_feature_indicies']]}), rule_dict['score'], np.nan)
        
        return out
        
    ##########################################################################
    #function to apply class model
    ##########################################################################
    
    #old
    # def apply_model(self, logic_models, X):
        
    #     #create output ndarry
    #     out_arr = np.ndarray((X.shape[0], logic_models[0].size))
    #     score_out_arr = np.ndarray((X.shape[0], logic_models[0].size))
        
    #     #loop through model and apply all rules
    #     counter = 0
    #     for rule in logic_models[0]:
            
    #         out_arr[:,counter] = self.apply_logic(rule['rule'], X)
    #         score_out_arr[:,counter] = self.apply_logic(rule['rule'], X, rule['score'], default=np.nan)

    #         counter += 1
        
    #     return out_arr, score_out_arr
    
    def apply_model(self, logic_models, X):
        
        check_is_fitted(self, "is_fitted_")
        
        #apply logic
        out = [self.apply_logic(X, rule['rule']) for rule in logic_models[0]]
        
        if len(out) > 0:
            score_out_arr = np.stack(np.array(out), axis = 1)
            
            #get binary array
            out_arr = (~np.isnan(score_out_arr)).astype(int)
        else:
            score_out_arr = np.ndarray((X.shape[0], 1))
            
            #get binary array
            out_arr = (~np.isnan(score_out_arr)).astype(int)
        
        return out_arr, score_out_arr
    
    ##########################################################################
    #function to get worst rule based on permuation importance
    ##########################################################################
    
    def perm_drop(self, X, y, logic_model, sample_size=1000):
        
        #take sample
        sample = np.random.randint(X.shape[0], size=sample_size)
        
        #subset input data
        X_batch = X[sample]
        y_batch = y[sample]
        
        #prediction array
        pred_arr = self.apply_model(logic_model, X_batch)[1]
        
        #current predictions based on logic model
        current_pred = np.nanmean(pred_arr,1)
        
        #baseline metric score
        metric_baseline = self.scoring_param(y_batch[~np.isnan(current_pred)], current_pred[~np.isnan(current_pred)])
        
        #output array
        perm_arr = np.ndarray((pred_arr.shape[1], 2))
        
        #loop and get permutation importances
        for col in range(pred_arr.shape[1]):
            
            new_pred = np.nanmean(np.delete(pred_arr, col, axis=1),1)
        
            metric_without_feature = self.scoring_param(y_batch[~np.isnan(new_pred)], new_pred[~np.isnan(new_pred)])
        
            change = metric_baseline - metric_without_feature
            
            perm_arr[col, 0] = col
            perm_arr[col, 1] = change
        
        #sort and get lowest value
        drop_col = perm_arr[perm_arr[:, 1].argsort()][0, 0]
        
        return drop_col.astype(int)

    ##########################################################################
    #function to predict 
    ##########################################################################

    def predict(self, X, return_audit_trail=False, fill_nan=True):
        
        check_is_fitted(self, "is_fitted_")
        
        X = check_array(X)
        
        # out_arr = np.ndarray((X.shape[0], 1))
        # audit_arr = np.ndarray((X.shape[0], 1))
            
        #out_arr[:,_class] = np.max(self.apply_class_model(self.logic_models_, _class, X)[0], axis = 1)
        
        model_pred = self.apply_model(self.logic_models_, X)[1]
        
        out_arr = np.nanmean(model_pred, 1)
        
        #fill any nans with mean
        if fill_nan:
            out_arr = np.nan_to_num(out_arr, np.nanmean(out_arr))

        if return_audit_trail:
            rules = np.array([rule['name'] for rule in self.logic_models_[0]])
            audit_arr = np.array([rules[np.where(x != 0)] for x in self.apply_model(self.logic_models_, X)[0]])
            
            return (out_arr, audit_arr)

        return out_arr
    
    ##########################################################################
    #function to get feature importance
    ##########################################################################
    
    def get_feature_importances(self):
        
        check_is_fitted(self, "is_fitted_")
        
        out = {}
        for _class in self.logic_models_.keys():
            feature_arr = np.array([])
            for rule in  self.logic_models_[_class]:
                feature_arr = np.append(feature_arr, [re.sub("(^X\\[\\'|\\'\\]$)","", f) for f in re.findall("X\\[\\'\w+\\'\\]",rule['logic'])])
            
            unique = np.unique(feature_arr, return_counts=True)
            out[_class] = pd.DataFrame({'feature': unique[0], 'count': unique[1], 'percentage': (unique[1] / np.sum(unique[1]))}).sort_values('percentage', ascending=False)
        return out
    
    ##########################################################################
    #function to get rules
    ##########################################################################
    
    def get_model_rules(self):
        
        check_is_fitted(self, "is_fitted_")
        
        out = {}
        rule_arr = np.array([])
        for rule in  self.logic_models_[0]:
            rule_arr = np.append(rule_arr, {'name':rule['name'],
                                            'input_features':rule['input_features'],
                                            'logic':rule['logic'],
                                            'score':rule['rule']['score'][0],
                                            'cv_score':rule['cv_score'],
                                            'p_value':rule['p_value']})
            
            out = pd.DataFrame().from_records(rule_arr)
        return out
    
    ##########################################################################
    #function to fit model
    ##########################################################################
    
    def fit(self, X, y, feature_names=None, X_eval=None, y_eval=None):
        
        #set logic models attribute
        setattr(self, 'logic_models_', {})
        
        #set best score attribute
        setattr(self, 'best_scores_', {})
        
        #set is_fitted attribute
        setattr(self, 'is_fitted_', True)
        
        #check input
        X, y = check_X_y(X, y, y_numeric=True, force_all_finite=False)
        
        X = check_array(X)
        # X = X.astype(float)
        # y = y.astype(float)
        
        #get feature names
        if feature_names == None:
            self.feature_names_in_ = np.array(['X'+i for i in np.arange(X.shape[1]).astype(str)])
            self.n_features_in_ = len(self.feature_names_in_)
        else:
            self.feature_names_in_ = np.array(feature_names)
            self.n_features_in_ = len(self.feature_names_in_)
    
        #parition X if X_eval or y_eval is None
        if X_eval is None or y_eval is None:
            #randomize indicies
            indices = np.random.permutation(X.shape[0])
            #get size of eval set
            size = round(X.shape[0] * 0.7)
            #get training and test indicies based on size
            training_idx, test_idx = indices[:size], indices[size:]
            #subset X and X_eval
            X_train = X[training_idx,:]
            y_train = y[training_idx]
            X_eval = X[test_idx,:]
            y_eval = y[test_idx]
        else:
            X_train = X
            y_train = y
            X_eval = X_eval
            y_eval = y_eval
        
        #set model attribtues
        self.logic_models_[0] = np.array([])
        self.best_scores_[0] = 0
        early_stopping = 0
        
        #run iterations
        for i in range(self.max_iter):
        
            #create unique id for tree
            tree_id = str(uuid.uuid4())
            
            #get sample
            # print('get sample')
            X_batch, y_batch, features_batch, features_batch_indicies = self.get_sample(X_train, y_train, self.feature_names_in_)
            
            #fit tree
            #print('create tree')
            tree = self.fit_tree(X_batch, y_batch)
            
            #get rules
            #print('extract rules')
            rules = self.get_rules(tree, features_batch, features_batch_indicies, tree_id)
            
            #evaluate rules
            for rule in rules:
                
                if rule['logic'] in [rule['logic'] for rule in self.logic_models_[0]]:
                    continue
                
                #get target for class
                target = y_eval
                
                #create cross validation sets
                kf = KFold(n_splits=3, shuffle=True)
                kf.get_n_splits(X_eval)
                
                #output for cv results
                cv_results = np.ndarray(shape=(0,2))
                
                for train_index, test_index in kf.split(X_eval):
                    X_cv = X_eval[test_index, :]
                    y_cv = y_eval[test_index]
                    
                    #apply rule
                    logic_pred = self.apply_logic(X_cv, rule)
                    
                    #get scoring metrics
                    if logic_pred[~np.isnan(logic_pred)].shape[0] == 0:
                        cv_score = np.nan
                    else:
                        cv_score = self.rule_scoring_param(y_cv[~np.isnan(logic_pred)], logic_pred[~np.isnan(logic_pred)])
                    
                    #get variable p value
                    p_value = np.nan_to_num(f_regression(np.nan_to_num(logic_pred).reshape(-1,1), y_cv)[1][0], nan=1)
    
                    ##########################################################
                    #continue working here
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, p_value])))
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) > self.keep_threshold:
                   # print('rule useless')
                    new_best_scores = self.best_scores_.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self.logic_models_[0]) < 1:
                    
                    #create dict for new rule
                    pipe_item = {'score':rule['score'],
                     'cv_score':np.mean(cv_results[:,0]),
                     'p_value':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #append new rule to class model
                    self.logic_models_[0] = np.append(self.logic_models_[0], pipe_item)
    
                    #predict with class model
                    pred = np.nan_to_num(np.nanmean(self.apply_model(self.logic_models_, X_eval)[1], 1),0) # >= 0.5).astype(int)
              
                    #get start score
                    self.best_scores_[0] = self.scoring_param(target, pred)

                    new_best_scores = self.best_scores_.copy()
            
                #else check to see if rule improves overall class model
                else:
                    #create dict for new rule
                    pipe_item = {'score':rule['score'],
                     'cv_score':np.mean(cv_results[:,0]),
                     'p_value':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #update logic pipe
                    new_logic_model = np.append(self.logic_models_[0], pipe_item)
                    
                    #prune model
                    if self.prune_method == 'smart' and new_logic_model.shape[0] > self.n_twigs:
                        #get rule to drop based on perm importance
                        drop_index = self.perm_drop(X_eval, target, {0:new_logic_model})
                        #drop index
                        new_logic_model = {0:np.delete(new_logic_model, drop_index)}
                    else:
                        #sort and trim logic pipe
                        new_logic_model = {0:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('cv_score', ascending=True).head(self.n_twigs).to_dict(orient='records'))}
                        
                    #predict with class model
                    new_pred = np.nan_to_num(np.nanmean(self.apply_model(new_logic_model, X_eval)[1], 1),0)
                    
                    #get start score
                    #new_score = self.scoring_param(target[~np.isnan(new_pred)], new_pred[~np.isnan(new_pred)])
                    new_score = self.scoring_param(target, new_pred)

                    new_best_scores = self.best_scores_.copy()                  
                    
                    if new_score > self.best_scores_[0]:
                        self.logic_models_[0] = new_logic_model[0]
                        new_best_scores[0] = new_score
                        
            #early stopping criteris
            if new_best_scores == self.best_scores_:
                early_stopping +=1   
            else:
                self.best_scores_ = new_best_scores
                early_stopping = 1   
                        
            if early_stopping >= self.n_iter_no_change and i > self.min_iter:
                break
            
            if self.verbose > 0:
                print('iter: {ITER}, best_scores: {BEST}, no_improvment_iters: {NIP}'.format(ITER=i, BEST=self.best_scores_[0], NIP=early_stopping))
                
        return self
    
    ##########################################################################
    #function to partial fit model
    #currently, this only looks for new rules on for an existing fitted model
    ##########################################################################
    
    def partial_fit(self, X, y, feature_names=None, X_eval=None, y_eval=None, recalculate=False):
        
        check_is_fitted(self, "is_fitted_")
        
        #check input
        X, y = check_X_y(X, y, y_numeric=True, force_all_finite=False)
        
        X = check_array(X)
        # X = X.astype(float)
        # y = y.astype(float)
        
        #recalculate score
        if recalculate:
            #predict model
            pred = np.nan_to_num(np.nanmean(self.apply_model(self.logic_models_, X_eval)[1], 1),0)
                                
            #get start score
            new_score = self.scoring_param(y_eval, pred)
            
            if self.verbose > 0:
                print('partial fit - starting score: {START}, recalculated score: {NEW}'.format(START= self.best_scores_[0], NEW=new_score))
            
            self.best_scores_[0] = new_score
            
        #get feature names
        if feature_names == None:
            feature_names = np.array(['X'+i for i in np.arange(X.shape[1]).astype(str)])
            n_features = len(feature_names)
        else:
            feature_names = np.array(feature_names)
            n_features = len(feature_names)
        
        #check input features
        if self.n_features_in_ != n_features:
            raise ValueError('number of features for partial_fit do not match self.n_features_in_ from original fit')
            
        if not np.array_equal(self.feature_names_in_, feature_names):
            raise ValueError('feature names for partial_fit do not match self.feature_names_in_ from original fit')
    
        #parition X if X_eval or y_eval is None
        if X_eval is None or y_eval is None:
            #randomize indicies
            indices = np.random.permutation(X.shape[0])
            #get size of eval set
            size = round(X.shape[0] * 0.7)
            #get training and test indicies based on size
            training_idx, test_idx = indices[:size], indices[size:]
            #subset X and X_eval
            X_train = X[training_idx,:]
            y_train = y[training_idx]
            X_eval = X[test_idx,:]
            y_eval = y[test_idx]
        else:
            X_train = X
            y_train = y
            X_eval = X_eval
            y_eval = y_eval
        
        early_stopping = 0
        #run iterations
        for i in range(self.max_iter):
        
            #create unique id for tree
            tree_id = str(uuid.uuid4())
            
            #get sample
            X_batch, y_batch, features_batch, features_batch_indicies = self.get_sample(X_train, y_train, self.feature_names_in_)
            
            #fit tree
            tree = self.fit_tree(X_batch, y_batch)
            
            #get rules
            rules = self.get_rules(tree, features_batch, features_batch_indicies, tree_id)
            
            #evaluate rules
            for rule in rules:
                
                if rule['logic'] in [rule['logic'] for rule in self.logic_models_[0]]:
                    continue
                
                #get target for class
                target = y_eval
                
                #create cross validation sets
                kf = KFold(n_splits=3, shuffle=True)
                kf.get_n_splits(X_eval)
                
                #output for cv results
                cv_results = np.ndarray(shape=(0,2))
                
                for train_index, test_index in kf.split(X_eval):
                    X_cv = X_eval[test_index, :]
                    y_cv = y_eval[test_index]
                    
                    #apply rule
                    logic_pred = self.apply_logic(X_cv, rule)
                                        
                    #get scoring metrics
                    if logic_pred[~np.isnan(logic_pred)].shape[0] == 0:
                        cv_score = np.nan
                    else:
                        cv_score = self.rule_scoring_param(y_cv[~np.isnan(logic_pred)], logic_pred[~np.isnan(logic_pred)])
                    
                    #get variable p value
                    p_value = np.nan_to_num(f_regression(np.nan_to_num(logic_pred).reshape(-1,1), y_cv)[1][0], nan=1)
    
                    ##########################################################
                    #continue working here
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, p_value])))
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) > 0.05:
                   # print('rule useless')
                    new_best_scores = self.best_scores_.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self.logic_models_[0]) < 1:
                   # print('no rules in model, add rule')
                    
                    #create dict for new rule
                    pipe_item = {'score':rule['score'],
                     'cv_score':np.mean(cv_results[:,0]),
                     'p_value':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #append new rule to class model
                    self.logic_models_[0] = np.append(self.logic_models_[0], pipe_item)

                    #predict model
                    pred = np.nan_to_num(np.nanmean(self.apply_model(self.logic_models_, X_eval)[1], 1),0)
                                        
                    #get start score
                    self.best_scores_[0] = self.scoring_param(target, pred)

                    new_best_scores = self.best_scores_.copy()
            
                #else check to see if rule improves overall class model
                else:
                    #create dict for new rule
                    pipe_item = {'score':rule['score'],
                     'cv_score':np.mean(cv_results[:,0]),
                     'p_value':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #update logic pipe
                    new_logic_model = np.append(self.logic_models_[0], pipe_item)
                    
                    #prune model
                    if self.prune_method == 'smart' and new_logic_model.shape[0] > self.n_twigs:
                        #get rule to drop based on perm importance
                        drop_index = self.perm_drop(X_eval, target, {0:new_logic_model})
                        #drop index
                        new_logic_model = {0:np.delete(new_logic_model, drop_index)}
                    else:
                        #sort and trim logic pipe
                        new_logic_model = {0:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('cv_score', ascending=True).head(self.n_twigs).to_dict(orient='records'))}

                    #predict with class model
                    new_pred = np.nan_to_num(np.nanmean(self.apply_model(new_logic_model, X_eval)[1], 1),0)
                    
                    #get start score
                    new_score = self.scoring_param(target, new_pred)

                    new_best_scores = self.best_scores_.copy()
                    
                    #compare scores
                    if new_score > self.best_scores_[0]:
                        self.logic_models_[0] = new_logic_model[0]
                        new_best_scores[0] = new_score
                        
            #early stopping criteris
            if new_best_scores == self.best_scores_:
                early_stopping +=1   
            else:
                self.best_scores_ = new_best_scores
                early_stopping = 1   
                        
            if early_stopping >= self.n_iter_no_change and i > self.min_iter:
                break
            
            if self.verbose > 0:
                print('iter: {ITER}, best_scores: {BEST}, no_improvment_iters: {NIP}'.format(ITER=i, BEST=self.best_scores_[0], NIP=early_stopping))
        
        return self
    
    ##########################################################################
    #function to partial fit model
    #currently, this only looks for new rules on for an existing fitted model
    ##########################################################################
    
    def score(self, X, y):
        # Check if the estimator is fitted
        check_is_fitted(self, "is_fitted_")
        # Implement your scoring logic here
        # For example, you can calculate accuracy
        preds = self.predict(X)
        
        score = self.scoring_param(y, preds)
        return score
    
    
                
# ##############################################################################
# #testing
# ##############################################################################
# from sklearn.utils.estimator_checks import check_estimator
# from sklearn.utils.estimator_checks import parametrize_with_checks


# reg = TwigEnsembleRegressor(max_iter = 10000, n_iter_no_change = 250, n_twigs=250, verbose=0, prune_method='smart')


# check_estimator(reg)

# checks = check_estimator(reg, generate_only=True)

# for check in checks:
#     print(check)


# from sklearn.datasets import fetch_california_housing


# df, target = fetch_california_housing(return_X_y=True, as_frame=True)



# X = df[['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']].values
# y = target.values

# #initiate model
# model = TwigEnsembleRegressor(min_iter = 1000, max_iter = 10000, n_iter_no_change = 50, n_twigs=3, verbose=1, prune_method='smart')

# #train model
# model.fit(X, y, feature_names=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup'])

# #predict
# model.predict(X)

# #score
# model.score(X, y)

# #get rules
# rules = model.get_model_rules()

# #partial fit
# model.partial_fit(X, y, feature_names=['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup'])


# #using gridsearchcv and pipeline

# from sklearn.compose import ColumnTransformer
# from sklearn.pipeline import Pipeline
# from sklearn.impute import SimpleImputer
# import category_encoders as ce
# from sklearn.model_selection import GridSearchCV
# from sklearn import set_config


# num_features = ['MedInc', 'HouseAge', 'AveRooms', 'AveBedrms', 'Population', 'AveOccup']

# set_config(transform_output="pandas")


# SimpleImputer.get_feature_names_out = (lambda self, names=None:
#                                        self.feature_names_in_)

# #create preprocessing steps
# numeric_transformer = Pipeline(steps=[
#     ('imputer', SimpleImputer(strategy='constant', fill_value=-1)),
#     ])

# col_preprocessor = ColumnTransformer(
#     transformers=[
#         ('num', numeric_transformer, num_features)])

# pipe = Pipeline(steps=[('preprocessor', col_preprocessor),
#                       ('model', TwigEnsembleRegressor(min_iter = 100, max_iter = 10000, n_iter_no_change = 20, n_twigs=5, verbose=1)),
#                       ])


# col_preprocessor.fit_transform(df)


# col_preprocessor.get_feature_names_out()

# pipe['preprocessor'].feature_names_in_

# #setup parameter grid
# param_grid = {
#     'model__prune_method': ['dumb', 'smart'],
#     'model__keep_threshold': [0.05],
#     'model__max_batch_features': [0.5],
# }

# #setup gridsearch
# grid_search = GridSearchCV(pipe, param_grid, cv=3, scoring = 'r2', verbose = 1, n_jobs =4)

# #train model
# grid_search.fit(df, target)

# print('best CV score: {SCORE}'.format(SCORE=grid_search.best_score_))
# print('best parameters: {PARAMS}'.format(PARAMS=grid_search.best_params_))

# cv_results = pd.DataFrame(grid_search.cv_results_)


# grid_search.predict(df)


# rules = grid_search.best_estimator_['model'].get_model_rules()