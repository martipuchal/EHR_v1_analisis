# Libs
import polars as pl

import numpy as np
from sklearn.impute import KNNImputer
# Params
max_sample = 24423968  # None max 524_423_968

# Path
disc_E = "E:\\flexiaging_modelling_ehr\\"

global_analitics_df = pl.read_csv(disc_E + "FLEXAG_entregable_variables_analitiques_20230130_080921.txt", separator="|",
                                  n_rows=max_sample)

print("Coplete DF")
print(global_analitics_df)

compress_analitics_df = global_analitics_df.pivot(
    index=["idp", "dat"],
    on="agr",
    values="val",
    aggregate_function="mean").fill_null(np.nan)

print("Impute DF")
print(compress_analitics_df)
imputer = KNNImputer(n_neighbors=2)
compress_analitics_df_imputed = imputer.fit_transform(compress_analitics_df.drop("idp"))
print(compress_analitics_df_imputed)

#compress_analitics_df_imputed = pl.DataFrame(compress_analitics_df_imputed).with_columns(compress_analitics_df["idp"])
print(compress_analitics_df_imputed)

compress_analitics_df_imputed.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\wideformat_raw_analitics_NaN.csv")
