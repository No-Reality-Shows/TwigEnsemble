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
import joblib
#set working directory
#os.chdir("C:/Users/JonTr003/OneDrive - Corporate/python/projects/auto_decision_engine")

import warnings
#filter warnings - mostly for plotting
warnings.filterwarnings("ignore")

#import plotting_functions as plots 
pd.set_option('display.float_format', '{:.4f}'.format)

#for model
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import KFold
from sklearn.model_selection import GridSearchCV
from sklearn import metrics
from sklearn.tree import _tree
import uuid
import woe_IV

##############################################################################
#model class
##############################################################################

class TwigEnsembleClassifier:
    
    ##########################################################################
    #inititate classifier
    ##########################################################################
    
    def __init__(self, 
                 max_iter=1000, 
                 n_iter_no_change=100,
                 n_twigs_per_class=100,
                 scoring_param='average_precision',
                 max_batch_size=1000,
                 max_batch_features=0.25,
                 verbose = 0):
        
        self._max_iter = max_iter
        self._n_iter_no_change = n_iter_no_change
        self._n_twigs_per_class = n_twigs_per_class
        self._scoring_param = scoring_param
        self._max_batch_size = max_batch_size
        self._max_batch_features = max_batch_features
        self._verbose = verbose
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
            feat_sample_size = np.random.randint(1, X.shape[1] * self._max_batch_features,1)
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

    def get_rules(self, tree, feature_names_batch, feature_names_batch_indicies, class_names, name_prefix = ''):
        
        #funtion to get feature indicies
        # def get_feature_intersection(features_batch, feature_names):
        #     out = []
        #     for f in features_batch:
        #         counter = 0
        #         for ff in np.array(feature_names):
        #             if f == ff:
        #                 out.append(counter)
        #             counter+=1
        #     return np.array(out)
        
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
                    if class_names is None:
                        classes = path[-1][0][0]
                        l = np.argmax(classes)
                        rule['score'] = np.round(100.0*classes[l]/np.sum(classes),2)
                    else:
                        classes = path[-1][0][0]
                        l = np.argmax(classes)
                        rule['score'] = np.round(100.0*classes[l]/np.sum(classes),2)
                        rule['class'] = class_names[l]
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
        param_grid = {'criterion':np.random.choice(['entropy', 'gini'], 1),
                      'splitter':np.random.choice(['random', 'best'], 1),
                      'max_depth': np.random.choice([1,2,3,4,5], p=[0.25,0.35,0.25,0.1,0.05], size=1),
                      'class_weight':['balanced']
                    }
        
        #scoring param
        scoring_param = np.random.choice(['precision', 'f1', 'recall', 'balanced_accuracy'], 1)[0]
    
        #gridsearch
        grid_search = GridSearchCV(DecisionTreeClassifier(), param_grid, cv=3, scoring = scoring_param, verbose=0, n_jobs = -1)		
    
        #train model
        grid_search.fit(X, y)
        
        return grid_search.best_estimator_
    
    ##########################################################################
    #function to apply individual rule
    ##########################################################################
    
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

    def apply_class_model(self, logic_models, _class, X):
        
        #create output ndarry
        out_arr = np.ndarray((X.shape[0], logic_models[_class].size))
        score_out_arr = np.ndarray((X.shape[0], logic_models[_class].size))
        
        #loop through model and apply all rules
        counter = 0
        for rule in logic_models[_class]:
            
            out_arr[:,counter] = self.apply_logic(rule['rule'], X)
            score_out_arr[:,counter] = self.apply_logic(rule['rule'], X, rule['cv_score'], default=np.nan)

            counter += 1
        
        return out_arr, score_out_arr
    
    ##########################################################################
    #function to predict with all class models
    ##########################################################################

    # def predict(self, X, return_audit_trail=False):
        
    #     out_arr = np.ndarray((X.shape[0], len(self._logic_models.keys())))
    #     audit_arr = np.ndarray((X.shape[0], len(self._logic_models.keys())))
        
    #     #loop through models and apply all rules
    #     for _class in self._logic_models.keys():
            
    #         #out_arr[:,_class] = np.max(self.apply_class_model(self._logic_models, _class, X)[0], axis = 1)
    #         out_arr[:,_class] = (np.nanmean(self.apply_class_model(self._logic_models, _class, X)[1], 1) >= 0.5).astype(int)
            
    #         if return_audit_trail:
    #             rules = np.array([rule['name'] for rule in self._logic_models[_class]])
    #             audit_arr[:,_class] = np.array([rules[np.where(x != 0)] for x in model.apply_class_model(model._logic_models, 1, X_eval)[0]])
                
    #             return (out_arr, audit_arr)

    #     return out_arr
    
    ##########################################################################
    #function to predict with all class models
    ##########################################################################

    def predict_proba(self, X, return_audit_trail=False):
        
        out_arr = np.ndarray((X.shape[0], len(self._logic_models.keys())))
        audit_dict = {}
        
        #loop through models and apply all rules
        for _class in self._logic_models.keys():
            
            model_output = self.apply_class_model(self._logic_models, _class, X)
            out_arr[:,_class] = np.nanmean(model_output[1], axis = 1)
            
            if return_audit_trail:
                rules = np.array([rule['name'] for rule in self._logic_models[_class]])
                audit_dict[_class] = np.array([','.join(list(rules[np.where(x != 0)])) for x in model_output[0]])
           
        #replace np.nan with 0
        out_arr[np.isnan(out_arr)] = 0
                
        if return_audit_trail:
            return (out_arr, audit_dict)
            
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
        for _class in self._logic_models.keys():
            rule_arr = np.array([])
            for rule in  self._logic_models[_class]:
                rule_arr = np.append(rule_arr, {'name':rule['name'],
                                                'input_features':rule['input_features'],
                                                'logic':rule['logic'],
                                                'cv_score':rule['cv_score'],
                                                'iv_score':rule['iv_score']})
                
                out[_class] = pd.DataFrame().from_records(rule_arr)
        return out
    
    ##########################################################################
    #function to fit model
    ##########################################################################
    
    def fit(self, X, y, feature_names=None, X_eval=None, y_eval=None):
        
        #get classes
        classes = np.unique(y)
        
        #get feature names
        if feature_names == None:
            feature_names = np.array(['X'+i for i in np.arange(X.shape[1]).astype(str)])
        else:
            feature_names = np.array(feature_names)

        #add logic models and scores for each class
        for _class in classes:
            self._logic_models[_class] = np.array([])
            self._best_scores[_class] = 0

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
           # print('get sample')
            X_batch, y_batch, features_batch, features_batch_indicies = self.get_sample(X_train, y_train, feature_names)
            
            #print('features', features_batch)
            #print('features', features_batch_indicies)
            
            #fit tree
            #print('create tree')
            tree = self.fit_tree(X_batch, y_batch)
            
            #get rules
            #print('extract rules')
            rules = self.get_rules(tree, features_batch, features_batch_indicies, classes, tree_id)
            
            #print('eval rules')
            #evaluate rules
            for rule in rules:
                
               # print('eval rule {RULE}'.format(RULE = rule['name']))
                #skip rule if it already exists in model
                #print(rule)
                
                if rule['logic'] in [rule['logic'] for rule in self._logic_models[rule['class']]]:
                    continue
                
                #get target for class
                target = (y_eval == rule['class']).astype(int)
                
                #create cross validation sets
                #print('get cv folds')
                kf = KFold(n_splits=3, shuffle=True)
                kf.get_n_splits(X_eval)
                
                #output for cv results
                cv_results = np.ndarray(shape=(0,2))
                
                for train_index, test_index in kf.split(X_eval):
                    X_cv = X_eval[test_index, :]
                    y_cv = (y_eval[test_index] == rule['class']).astype(int)
                    
                    #apply rule
                    logic_pred = self.apply_logic(rule, X_cv)
                    
                    #print('preds', logic_pred)
                    
                    #get metrics
                    cv_score = metrics.precision_score(y_cv, logic_pred, zero_division=0)
                    
                    #print('cv score', cv_score)
                    
                    
                    ##########################################################
                    #continue working here
                    iv_df = pd.DataFrame({'__target__':y_cv, '__rule_test__':logic_pred})
                    
                    #print('iv df', iv_df)
                    
                    iv_score = woe_IV.get_IV(iv_df, '__rule_test__', '__target__')[0]
                    
                    #print('iv score', iv_score)
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, iv_score])))
                    
               # print('cv_results', cv_results)
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) < 0.02:
                   # print('rule useless')
                    new_best_scores = self._best_scores.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self._logic_models[rule['class']]) < 1:
                   # print('no rules in model, add rule')
                    
                    #create dict for new rule
                    pipe_item = {'cv_score':np.mean(cv_results[:,0]),
                     'iv_score':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #print(pipe_item)
                    
                    #append new rule to class model
                    self._logic_models[rule['class']] = np.append(self._logic_models[rule['class']], pipe_item)
                    
                    #print('')
                    #print('')
                    #print('model',self._logic_models)
    
                    #predict with class model
                    class_pred = np.nanmean(self.apply_class_model(self._logic_models, rule['class'], X_eval)[1], 1) # >= 0.5).astype(int)
                    
                    #replace np.nan with 0
                    class_pred[np.isnan(class_pred)] = 0
                    #print('class preds', class_pred)
                                        
                    #get start score
                    self._best_scores[rule['class']] = metrics.log_loss(target, class_pred)
                    
                    #print('best scores dict', self._best_scores)
                    
                    new_best_scores = self._best_scores.copy()
            
                #else check to see if rule improves overall class model
                else:
                    #create dict for new rule
                    pipe_item = {'cv_score':np.mean(cv_results[:,0]),
                     'iv_score':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #update logic pipe
                    new_logic_model = np.append(self._logic_models[rule['class']], pipe_item)
                    
                    #sort and trim logic pipe
                    new_logic_model = {rule['class']:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('iv_score', ascending=False).head(self._n_twigs_per_class).to_dict(orient='records'))}
                    
                    #predict with class model
                    new_class_pred = np.nanmean(self.apply_class_model(new_logic_model, rule['class'], X_eval)[1], 1)# >= 0.5).astype(int)
                    
                    #replace np.nan with 0
                    new_class_pred[np.isnan(new_class_pred)] = 0
                    
                    #get start score
                    new_score = metrics.log_loss(target, new_class_pred)
                    
                   # print('old score', self._best_scores[rule['class']])
                    #print('new score', new_score)
                    
                    new_best_scores = self._best_scores.copy()
                    
                    
                    if new_score < self._best_scores[rule['class']]:
                        #print('add rule to pipeline')
                        self._logic_models[rule['class']] = new_logic_model[rule['class']]
                        new_best_scores[rule['class']] = new_score
                       # print('new best score', new_best_scores)
                        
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
        
        #get classes
        classes = np.unique(y)
        
        #get feature names
        if feature_names == None:
            feature_names = np.array(['X'+i for i in np.arange(X.shape[1]).astype(str)])
        else:
            feature_names = np.array(feature_names)
    
        # #add logic models and scores for each class
        # for _class in classes:
        #     self._logic_models[_class] = np.array([])
        #     self._best_scores[_class] = 0
    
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
           # print('get sample')
            X_batch, y_batch, features_batch, features_batch_indicies = self.get_sample(X_train, y_train, feature_names)
            
            #print('features', features_batch)
            #print('features', features_batch_indicies)
            
            #fit tree
            #print('create tree')
            tree = self.fit_tree(X_batch, y_batch)
            
            #get rules
            #print('extract rules')
            rules = self.get_rules(tree, features_batch, features_batch_indicies, classes, tree_id)
            
            #print('eval rules')
            #evaluate rules
            for rule in rules:
                
               # print('eval rule {RULE}'.format(RULE = rule['name']))
                #skip rule if it already exists in model
                #print(rule)
                
                if rule['logic'] in [rule['logic'] for rule in self._logic_models[rule['class']]]:
                    continue
                
                #get target for class
                target = (y_eval == rule['class']).astype(int)
                
                #create cross validation sets
                #print('get cv folds')
                kf = KFold(n_splits=3, shuffle=True)
                kf.get_n_splits(X_eval)
                
                #output for cv results
                cv_results = np.ndarray(shape=(0,2))
                
                for train_index, test_index in kf.split(X_eval):
                    X_cv = X_eval[test_index, :]
                    y_cv = (y_eval[test_index] == rule['class']).astype(int)
                    
                    #apply rule
                    logic_pred = self.apply_logic(rule, X_cv)
                    
                    #print('preds', logic_pred)
                    
                    #get metrics
                    cv_score = metrics.precision_score(y_cv, logic_pred, zero_division=0)
                    
                    #print('cv score', cv_score)
                    
                    
                    ##########################################################
                    #continue working here
                    iv_df = pd.DataFrame({'__target__':y_cv, '__rule_test__':logic_pred})
                    
                    #print('iv df', iv_df)
                    
                    iv_score = woe_IV.get_IV(iv_df, '__rule_test__', '__target__')[0]
                    
                    #print('iv score', iv_score)
                    
                    #append metrics to cv_results
                    cv_results = np.vstack((cv_results, np.array([cv_score, iv_score])))
                    
               # print('cv_results', cv_results)
                    
                #continue to next rule of rule is useless
                if np.mean(cv_results[:,1]) < 0.02:
                   # print('rule useless')
                    new_best_scores = self._best_scores.copy()
                    continue
                
                #add rule to class model if it has no rules
                elif len(self._logic_models[rule['class']]) < 1:
                   # print('no rules in model, add rule')
                    
                    #create dict for new rule
                    pipe_item = {'cv_score':np.mean(cv_results[:,0]),
                     'iv_score':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #print(pipe_item)
                    
                    #append new rule to class model
                    self._logic_models[rule['class']] = np.append(self._logic_models[rule['class']], pipe_item)
                    
                    #print('')
                    #print('')
                    #print('model',self._logic_models)
    
                    #predict with class model
                    class_pred = np.nanmean(self.apply_class_model(self._logic_models, rule['class'], X_eval)[1], 1) # >= 0.5).astype(int)
                    
                    #replace np.nan with 0
                    class_pred[np.isnan(class_pred)] = 0
                    #print('class preds', class_pred)
                                        
                    #get start score
                    self._best_scores[rule['class']] = metrics.log_loss(target, class_pred)
                    
                    #print('best scores dict', self._best_scores)
                    
                    new_best_scores = self._best_scores.copy()
            
                #else check to see if rule improves overall class model
                else:
                    #create dict for new rule
                    pipe_item = {'cv_score':np.mean(cv_results[:,0]),
                     'iv_score':np.mean(cv_results[:,1]),
                     'name': rule['name'],
                     'input_features': features_batch,
                     'input_feature_indicies': features_batch_indicies,
                     'logic': rule['logic_legible'],
                     'rule':rule}
                    
                    #update logic pipe
                    new_logic_model = np.append(self._logic_models[rule['class']], pipe_item)
                    
                    #sort and trim logic pipe
                    new_logic_model = {rule['class']:np.array(pd.DataFrame.from_records(new_logic_model).sort_values('iv_score', ascending=False).head(self._n_twigs_per_class).to_dict(orient='records'))}
                    
                    #predict with class model
                    new_class_pred = np.nanmean(self.apply_class_model(new_logic_model, rule['class'], X_eval)[1], 1)# >= 0.5).astype(int)
                    
                    #replace np.nan with 0
                    new_class_pred[np.isnan(new_class_pred)] = 0
                    
                    #get start score
                    new_score = metrics.log_loss(target, new_class_pred)
                    
                   # print('old score', self._best_scores[rule['class']])
                    #print('new score', new_score)
                    
                    new_best_scores = self._best_scores.copy()
                    
                    
                    if new_score < self._best_scores[rule['class']]:
                        #print('add rule to pipeline')
                        self._logic_models[rule['class']] = new_logic_model[rule['class']]
                        new_best_scores[rule['class']] = new_score
                       # print('new best score', new_best_scores)
                        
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
                    