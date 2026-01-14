# Libs
import polars as pl

# Params
max_sample = None  # None

# Path
disc_E = "E:\\flexiaging_modelling_ehr\\"



def diagnostic_subset(codi:list):
    global_diagnostics_df = pl.read_csv(disc_E + "FLEXAG_entregable_diagnostics_20230130_080921.txt", separator="|",
                                      n_rows=max_sample)


    filtered = global_diagnostics_df.filter(pl.col("cod").is_in(codi))

    filtered.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\diabetis_raw_diagnostic_subset.csv")
    print("Done")
    return filtered


if "__main__" == __name__:
    print("START")
    diabetis = ["E08","E09","E10","E11","E12","E13"]
    global_diagnostics_df = diagnostic_subset(diabetis)
    print("END")

    print("Open analitics")
    global_analitics_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\wideformat_raw_analitics_full.csv",
                                      n_rows=max_sample)

    print("Close analitics")
    print("Filtering")
    filtered_analitiques_diabetis_df = global_analitics_df.filter(pl.col("idp").is_in(global_diagnostics_df.select(pl.col("idp"))))
    print("Saving dataFrame")
    filtered_analitiques_diabetis_df.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\diabetis_raw_analitics_full.csv")
    print(filtered_analitiques_diabetis_df)
    print("True END")

    print("Going for control")
    filtered_analitiques_nodiabetis_df = global_analitics_df.filter(~pl.col("idp").is_in(global_diagnostics_df.select(pl.col("idp"))))
    filtered_analitiques_nodiabetis_df.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\nodiabetis_raw_analitics_full.csv")