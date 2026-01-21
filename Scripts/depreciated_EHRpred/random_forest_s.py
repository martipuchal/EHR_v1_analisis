# Libs
import polars as pl
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import  roc_curve, roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

# Cons
seed = 1999











if "__main__" == __name__:
    max_row = None
    diabetis_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\PCA\\diabetis_pca_analitics_full.csv",n_rows=max_row)
    print(diabetis_df)
    control_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\PCA\\control_pca_analitics_full.csv",n_rows=max_row)
    print(control_df)

    # Guardem els idp de cada grup
    diabetis_idp = diabetis_df["idp"]
    control_idp = control_df["idp"]

    # Eliminem la columna del dataframe
    diabetis_df = diabetis_df.drop("idp")
    control_df = control_df.drop("idp")

    X = pl.concat([diabetis_df, control_df]).to_pandas()
    Y = ["diabetis"]*diabetis_df.height+["control"]*control_df.height

    print(len(Y))

    X_train,X_test,y_train,y_test = train_test_split(X, Y, test_size=0.2, random_state=seed)

    ## Random forest ##
    print("\n","##Random Forest moodel:##")
    classifier = RandomForestClassifier(n_estimators=200, random_state=seed)
    classifier.fit(X_train, y_train)

    # Evaluate the RF method
    y_pred_prob_RF = classifier.predict_proba(X_test)[:, 1]

    s = []
    for e in y_test:
        if e == "control":
            s.append(0)
        else:
            s.append(1)
    y_test = s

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

    s = []
    for e in y_train:
        if e == "control":
            s.append(0)
        else:
            s.append(1)
    y_train = s

    # Create regression matrices
    dtrain_reg = xgb.DMatrix(X_train, y_train, enable_categorical=True)
    dtest_reg = xgb.DMatrix(X_test, y_test, enable_categorical=True)

    evals = [(dtrain_reg, "train"), (dtest_reg, "validation")]

    # Params
    params = {'eval_metric':"auc" }

    n = 10
    model = xgb.train(
        params=params,
        dtrain=dtrain_reg,
        num_boost_round=n,
        evals=evals,
        verbose_eval= 1
    )
    y_pred_prob_XG = model.predict(dtest_reg)
    fpr_x, tpr_x, thresholds_x = roc_curve(y_test, y_pred_prob_XG, pos_label=1)
    roc_auc = roc_auc_score(y_test, y_pred_prob_XG)
    plt.plot(fpr_x, tpr_x, label='ROC curve XGB (area = %0.2f)' % roc_auc)
    plt.legend()

    plt.show()
