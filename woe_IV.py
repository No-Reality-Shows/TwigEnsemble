# -*- coding: utf-8 -*-
"""
Created on Thu Jul  8 08:07:52 2021

@author: JonTr003
"""
#import category_encoders as ce
import pandas as pd
import numpy as np

#function to get WOE and IV
def get_IV(df, feature, target, regularization=1, fill_na=False):
    lst = []

    # optional
    if fill_na:
        df[feature] = df[feature].fillna("NULL")

    unique_values = df[feature].unique()
    for val in unique_values:
        lst.append([feature,                                                        # Feature name
                    val,                                                            # Value of a feature (unique)
                    df[(df[feature] == val) & (df[target] == 0)].count()[feature],  # Good (Fraud == 0)
                    df[(df[feature] == val) & (df[target] == 1)].count()[feature]   # Bad  (Fraud == 1)
                   ])
 
    data = pd.DataFrame(lst, columns=['Variable', 'Value', 'Good', 'Bad'])

        
    total_bad = df[df[target] == 1].count()[feature]
    total_good = df.shape[0] - total_bad
    
    regularization = 1
    
    data['Distribution Good'] = (data['Good'] + regularization)/ (total_good + (2*regularization))
    data['Distribution Bad'] = (data['Bad'] + regularization) / (total_bad + (2*regularization))
    data['WoE'] = np.log(data['Distribution Good'] / data['Distribution Bad'])

    data = data.replace({'WoE': {np.inf: 0, -np.inf: 0}})

    data['IV'] = data['WoE'] * (data['Distribution Good'] - data['Distribution Bad'])

    data = data.sort_values(by=['Variable', 'Value'], ascending=[True, True])
    data.index = range(len(data.index))

    iv = data['IV'].sum()

    return iv, data

def get_IVs(df, cat_cols, num_cols, target_col, q_cut=10):
    def get_pred_power(IV):
        out = None
        if IV < 0.02:
            out = 'useless'
        elif IV >= 0.02 and IV < 0.1:
            out = 'weak'
        elif IV >= 0.1 and IV < 0.3:
            out = 'medium'
        elif IV >= 0.3 and IV < 0.5:
            out = 'strong'
        elif IV >= 0.5:
            out = 'suspicious'
        else:
            out = 'unknown'
        return out
    try:
        #copy df
        df = df.copy()
        #create empty dataframe for information value
        IV_df = pd.DataFrame()
        WOE_df = pd.DataFrame()
        if len(cat_cols) > 0:
            for col in cat_cols:
                #get IV and woe for individual column
                IV, col_df = get_IV(df, col, target_col, fill_na=True)
                #append IV to IV_df
                IV_df = pd.concat([IV_df, pd.DataFrame({'column':[col], 'IV':[IV]})])
                #append col_df to WOE_df
                WOE_df = pd.concat([WOE_df, col_df])
        if len(num_cols) > 0:
            for col in num_cols:
                #get q_cuts
                df[col] = pd.qcut(df[col], q_cut, duplicates='drop')
                #add null category
                df[col] = df[col].cat.add_categories('NULL')
                #fill na values
                df[col] = df[col].fillna('NULL')
                #get IV and woe for individual column
                IV, col_df = get_IV(df, col, target_col, fill_na=False)
                #append IV to IV_df
                IV_df = pd.concat([IV_df, pd.DataFrame({'column':[col], 'IV':[IV]})])
                #append col_df to WOE_df
                WOE_df = pd.concat([WOE_df, col_df])
        #add predictive power to IV_df
        IV_df['pred_power'] = IV_df['IV'].apply(lambda x: get_pred_power(x))
        return IV_df, WOE_df
    except Exception as e:
        print('ERROR: An error occured while getting information value for columns')
        print(str(e))
