# Libs
import polars as pl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import roc_curve, roc_auc_score, precision_recall_curve, make_scorer, precision_score, \
    average_precision_score,f1_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
from sklearn.impute import KNNImputer

# Cons
seed = 1999

max_row = None  # None

schema_df = {
    "nrow": pl.Int32,
    "idp": pl.String,
    "sdGLU": pl.Float64,
    "sdCOL": pl.Float64,
    "nANAL": pl.Float64,
    "AGE": pl.Float64,
    "sdIONOG": pl.Float64,
    "sdTSH": pl.Float64,
    "sdALCR": pl.Float64,
    "SEX": pl.Int32
}

cent_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Filtered\\cent_df_vector_ML_reg.csv",
                      n_rows=max_row, schema=schema_df, null_values=["NA", "N/A", "null"])
names = cent_df.columns
print(cent_df)
control_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Filtered\\nocent_df_vector_ML_reg.csv",
                         n_rows=max_row, schema=schema_df, null_values=["NA", "N/A", "null"])
print(control_df)

# Guardem els idp de cada grup
diabetis_idp = cent_df["idp"]
control_idp = control_df["idp"]

# Eliminem la columna del dataframe
cent_df = cent_df.drop(["nrow", "idp"])
control_df = control_df.drop(["nrow", "idp"])

# Imputation
imputer = KNNImputer(n_neighbors=5, keep_empty_features=True)
cent_df = imputer.fit_transform(cent_df)
imputer = KNNImputer(n_neighbors=5, keep_empty_features=True)
control_df = imputer.fit_transform(control_df)

cent_df = pl.DataFrame(cent_df)
control_df = pl.DataFrame(control_df)

X = pl.concat([cent_df, control_df]).to_pandas()
Y = [1] * cent_df.height + [0] * control_df.height

print(len(Y))

X_train, X_test, y_train, y_test = train_test_split(X, Y, test_size=0.2, random_state=seed, stratify=Y)

## Random forest ##
print("\n", "##Random Forest moodel:##")
classifier = RandomForestClassifier(n_estimators=200, random_state=seed)

classifier.fit(X_train, y_train)

# Evaluate the RF method
y_pred_prob_RF = classifier.predict_proba(X_test)[:, 1]

fpr, tpr, thresholds = roc_curve(y_test, y_pred_prob_RF, pos_label=1)
roc_auc = roc_auc_score(y_test, y_pred_prob_RF)

plt.figure()
plt.plot([0, 1], [0, 1], 'k--', label='No Skill')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve for the different models')
plt.plot(fpr, tpr, label='ROC curve RF (area = %0.2f)' % roc_auc)

# Create regression matrices
dtrain_reg = xgb.DMatrix(X_train, y_train, enable_categorical=True)
dtest_reg = xgb.DMatrix(X_test, y_test, enable_categorical=True)

evals = [(dtrain_reg, "train"), (dtest_reg, "validation")]

# Params
params = {'eval_metric': "aucpr", 'gamma': 1.5, 'learning_rate': 0.1, 'max_depth': 3, 'min_child_weight': 2, 'scale_pos_weight': 0.5}  # {'eval_metric': "aucpr","min_child_weight": 1,"max_depth": 6}
########
n = 40
model = xgb.train(
    params=params,
    dtrain=dtrain_reg,
    num_boost_round=n,
    evals=evals,
    verbose_eval=1,
    early_stopping_rounds=3
)
y_pred_prob_XG = model.predict(dtest_reg)
fpr_x, tpr_x, thresholds_x = roc_curve(y_test, y_pred_prob_XG, pos_label=1)
roc_auc = roc_auc_score(y_test, y_pred_prob_XG)
plt.plot(fpr_x, tpr_x, label='ROC curve XGB (area = %0.2f)' % roc_auc)
plt.legend()

plt.show()

precision, recall, thresholds2 = precision_recall_curve(y_test, y_pred_prob_XG)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, marker='.', label='PR Curve')
plt.xlabel('Recall')
plt.ylabel('Precision')
plt.title(f'Precision-Recall Curve (AUC = {roc_auc:.2f})')
plt.legend()
plt.show()

print("Feature importance")
print(names)
print(model.get_fscore())
print(f'F1-score: {0.6201550387596899:.2f} calculat manualment amb un threshold de 0.9023925')




if 1==0: # https://woteq.com/how-to-tune-xgboost-for-maximum-precision-or-recall/
    neg_count = y_train.count(0)
    pos_count = y_train.count(1)
    weight_for_recall = neg_count / pos_count

    # Scoring methods
    precision_scorer = make_scorer(precision_score, pos_label=1, zero_division=0)
    aucpr_scorer = make_scorer(average_precision_score, needs_proba=True)
    f1_scorer = make_scorer(f1_score,  pos_label=1)

    param_grid = {
        'max_depth': [3, 5, 7, 8, 9, 10],
        'min_child_weight': [1, 2, 5, 10, 15],
        'gamma': [0.01, 0.1, 0.2, 0.5, 1, 1.5],
        'learning_rate': [0.01, 0.01, 0.1, 1],
        'scale_pos_weight': [0.1, 0.5, 1, weight_for_recall]  # Test both balanced and imbalanced focus
    }

    grid_search = GridSearchCV(
        estimator=xgb.XGBClassifier(random_state=42, eval_metric='logloss'),
        param_grid=param_grid,
        scoring=aucpr_scorer,  # precision_scorer,  # Optimising for precision!
        cv=3,
        verbose=1
    )

    grid_search.fit(X_train, y_train)

    print(f"Best parameters for precision: {grid_search.best_params_}")

    print("Done")
