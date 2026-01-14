# Libs
import polars as pl

# Params
max_sample = 1000  # None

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
    aggregate_function="mean").fill_null(0)

print(compress_analitics_df)

compress_analitics_df.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\wideformat_raw_analitics_subset.csv")
