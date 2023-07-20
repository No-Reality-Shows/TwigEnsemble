# -*- coding: utf-8 -*-
"""
Created on Fri Oct 21 09:03:24 2022

@author: JonTr003
"""

import pandas as pd
import numpy as np
import os
import re
import time
#set working directory
#os.chdir("C:/Users/JonTr003/OneDrive - Corporate/python/projects/auto_decision_engine")

import warnings
#filter warnings - mostly for plotting
warnings.filterwarnings("ignore")

#import plotting_functions as plots 

pd.set_option('display.float_format', '{:.4f}'.format)

#for model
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

class TwigEnsembleRegressor:
    
    ##########################################################################
    #inititate classifier
    ##########################################################################
    
    def __init__(self, 
                 max_iter=1000, 
                 n_iter_no_change=100,
                 n_twigs=100,
                 max_batch_size=1000,
                 max_batch_features=0.25,
                 keep_threshold=0.05,
                 verbose = 0):
        
        self._max_iter = max_iter
        self._n_iter_no_change = n_iter_no_change
        self._n_twigs = n_twigs
        self._rule_scoring_param = metrics.mean_absolute_percentage_error
        self._scoring_param = metrics.r2_score
        self._max_batch_size = max_batch_size
        self._max_batch_features = max_batch_features
        self._verbose = verbose
        self._keep_threshold = keep_threshold
        self._best_scores = {}
        self._logic_models = {}
        
    ##########################################################################
    #function to take sample
    ##########################################################################

    def get_sample(self, X, y, feature_names):
        
        take_sample = True
        while take_sample:
            #get sample and feature sample size
            sample_size = np.random.randint(64,self._max_batch_size,1)
            feat_sample_size = np.random.randint(1, np.ceil(X.shape[1] * self._max_batch_features)+1,1)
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
    
    #sync
    def apply_logic(self, rule_dict, X, score=1, default=0):
        
            #set condition list
            condlist = [eval(rule_dict['logic'], {'X':X[:,rule_dict['input_feature_indicies']]})]
            
            #set choice list
            choicelist = [score]
             
            #apply logic
            out = np.select(condlist, choicelist, default=default)
            
            return out
        
    ##########################################################################
    #function to apply class model
    ##########################################################################
    #sync
    def apply_model(self, logic_models, X):
        
        #create output ndarry
        out_arr = np.ndarray((X.shape[0], logic_models[0].size))
        score_out_arr = np.ndarray((X.shape[0], logic_models[0].size))
        
        #loop through model and apply all rules
        counter = 0
        for rule in logic_models[0]:
            
            out_arr[:,counter] = self.apply_logic(rule['rule'], X)
            score_out_arr[:,counter] = self.apply_logic(rule['rule'], X, rule['score'], default=np.nan)

            counter += 1
        
        return out_arr, score_out_arr

    ##########################################################################
    #function to predict 
    ##########################################################################

    def predict(self, X, return_audit_trail=False):
        
        out_arr = np.ndarray((X.shape[0], 1))
        audit_arr = np.ndarray((X.shape[0], 1))
            
        #out_arr[:,_class] = np.max(self.apply_class_model(self._logic_models, _class, X)[0], axis = 1)
        out_arr[:,0] = np.nanmean(self.apply_model(self._logic_models, X)[1], 1)

        if return_audit_trail:
            rules = np.array([rule['name'] for rule in self._logic_models[0]])
            audit_arr = np.array([rules[np.where(x != 0)] for x in self.apply_model(self._logic_models, X)[0]])
            
            return (out_arr, audit_arr)

        return out_arr
    
    ##########################################################################
    #function to get feature importance
    ##########################################################################
    
    def get_feature_importances(self):
        out = {}
        for _class in self._logic_models.keys():
            feature_arr = np.array([])
            for rule in  self._logic_models[_class]:
                feature_arr = np.append(feature_arr, [re.sub("(^X\\[\\'|\\'\\]$)","", f) for f in re.findall("X\\[\\'\w+\\'\\]",rule['logic'])])
            
            unique = np.unique(feature_arr, return_counts=True)
            out[_class] = pd.DataFrame({'feature': unique[0], 'count': unique[1], 'percentage': (unique[1] / np.sum(unique[1]))}).sort_values('percentage', ascending=False)
        return out
    
    ##########################################################################
    #function to get rules
    ##########################################################################
    
    def get_model_rules(self):
        out = {}
        rule_arr = np.array([])
        for rule in  self._logic_models[0]:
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
        self._logic_models[0] = np.array([])
        self._best_scores[0] = 0
        early_stopping = 0
        
        #run iterations
        for i in range(self._max_iter):
        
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
                
                if rule['logic'] in [rule['logic'] for rule in self._logic_models[0]]:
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
                    logic_pred = self.apply_logic(rule, X_cv, rule['score'], np.nan)
                    
                    #get scoring metrics
                    if logic_pred[~np.isnan(logic_pred)].shape[0] == 0:
                        cv_score = np.nan
                    else:
                        cv_score = self._rule_scoring_param(y_cv[~np.isnan(logic_pred)], logic_pred[~np.isnan(logic_pred)])
                    
                    #get variable p value
                    p_value = np.nan_to_num(f_regression(np.nan_to_num(logic_pred).reshape(-1,1), y_cv)[1][0], nan=1)
    
                    ##########################################################
                    #continue working here
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, p_value])))
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) > self._keep_threshold:
                   # print('rule useless')
                    new_best_scores = self._best_scores.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self._logic_models[0]) < 1:
                    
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
                    self._logic_models[0] = np.append(self._logic_models[0], pipe_item)
    
                    #predict with class model
                    pred = np.nanmean(self.apply_model(self._logic_models, X_eval)[1], 1) # >= 0.5).astype(int)
              
                    #get start score
                    self._best_scores[0] = self._scoring_param(target[~np.isnan(pred)], pred[~np.isnan(pred)])

                    new_best_scores = self._best_scores.copy()
            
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
                    new_logic_model = np.append(self._logic_models[0], pipe_item)
                    
                    #sort and trim logic pipe
                    new_logic_model = {0:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('cv_score', ascending=True).head(self._n_twigs).to_dict(orient='records'))}
                    
                    #predict with class model
                    new_pred = np.nanmean(self.apply_model(new_logic_model, X_eval)[1], 1)
                    
                    #get start score
                    new_score = self._scoring_param(target[~np.isnan(new_pred)], new_pred[~np.isnan(new_pred)])
                    
                    new_best_scores = self._best_scores.copy()
                    
                    
                    if new_score > self._best_scores[0]:
                        self._logic_models[0] = new_logic_model[0]
                        new_best_scores[0] = new_score
                        
            #early stopping criteris
            if new_best_scores == self._best_scores:
                early_stopping +=1   
            else:
                self._best_scores = new_best_scores
                early_stopping = 1   
                        
            if early_stopping >= self._n_iter_no_change:
                break
            
            if self._verbose > 0:
                print('iter: {ITER}, best_scores: {BEST}, no_improvment_iters: {NIP}'.format(ITER=i, BEST=self._best_scores, NIP=early_stopping))
                
    ##########################################################################
    #function to partial fit model
    #currently, this only looks for new rules on for an existing fitted model
    ##########################################################################
    
    def partial_fit(self, X, y, feature_names=None, X_eval=None, y_eval=None):
        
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
        for i in range(self._max_iter):
        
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
                
                if rule['logic'] in [rule['logic'] for rule in self._logic_models[0]]:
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
                    logic_pred = self.apply_logic(rule, X_cv, rule['score'], np.nan)
                                        
                    #get scoring metrics
                    if logic_pred[~np.isnan(logic_pred)].shape[0] == 0:
                        cv_score = np.nan
                    else:
                        cv_score = self._rule_scoring_param(y_cv[~np.isnan(logic_pred)], logic_pred[~np.isnan(logic_pred)])
                    
                    #get variable p value
                    p_value = np.nan_to_num(f_regression(np.nan_to_num(logic_pred).reshape(-1,1), y_cv)[1][0], nan=1)
    
                    ##########################################################
                    #continue working here
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, p_value])))
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) > 0.05:
                   # print('rule useless')
                    new_best_scores = self._best_scores.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self._logic_models[0]) < 1:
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
                    self._logic_models[0] = np.append(self._logic_models[0], pipe_item)

                    #predict model
                    pred = np.nanmean(self.apply_model(self._logic_models, X_eval)[1], 1) 
                                        
                    #get start score
                    self._best_scores[0] = self._scoring_param(target[~np.isnan(pred)], pred[~np.isnan(pred)])

                    new_best_scores = self._best_scores.copy()
            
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
                    new_logic_model = np.append(self._logic_models[0], pipe_item)
                    
                    #sort and trim logic pipe
                    new_logic_model = {0:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('cv_score', ascending=True).head(self._n_twigs).to_dict(orient='records'))}

                    #predict with class model
                    new_pred = np.nanmean(self.apply_model(new_logic_model, X_eval)[1], 1)
                    
                    #get start score
                    new_score = metrics.r2_score(target[~np.isnan(new_pred)], new_pred[~np.isnan(new_pred)])

                    new_best_scores = self._best_scores.copy()
                    
                    #compare scores
                    if new_score > self._best_scores[0]:
                        self._logic_models[0] = new_logic_model[0]
                        new_best_scores[0] = new_score
                        
            #early stopping criteris
            if new_best_scores == self._best_scores:
                early_stopping +=1   
            else:
                self._best_scores = new_best_scores
                early_stopping = 1   
                        
            if early_stopping >= self._n_iter_no_change:
                break
            
            if self._verbose > 0:
                print('iter: {ITER}, best_scores: {BEST}, no_improvment_iters: {NIP}'.format(ITER=i, BEST=self._best_scores, NIP=early_stopping))
                    