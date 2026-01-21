# Libs
import polars as pl
from reshape import Pca_Reshaper

# Params
max_sample = None  # None

# Path
disc_E = "E:\\flexiaging_modelling_ehr\\"


def diagnostic_subset(codi: list):
    global_diagnostics_df = pl.read_csv(disc_E + "FLEXAG_entregable_diagnostics_20230130_080921.txt", separator="|",
                                        n_rows=max_sample)

    filtered = global_diagnostics_df.filter(pl.col("cod").is_in(codi))

    filtered.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\diabetis_raw_diagnostic_subset.csv")
    print("Done")
    return filtered


if "__main__" == __name__:
    print("START")
    diabetis = ["E11"]  # [f"C{i:02d}" for i in range(00, 70)] ["E08","E09","E10","E11","E12","E13"]
    global_diagnostics_df = diagnostic_subset(diabetis)
    print("END")

    print("Open analitics")
    #global_analitics_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\wideformat_raw_analitics_full.csv", n_rows=max_sample)
    global_analitics_df = pl.read_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\wideformat_raw_analitics_NaN.csv",
                                      n_rows=max_sample)
    print("Close analitics")
    print("Filtering")
    filtered_analitiques_diabetis_df = global_analitics_df.filter(
        pl.col("idp").is_in(global_diagnostics_df.select(pl.col("idp"))))
    print("Saving dataFrame")
    filtered_analitiques_diabetis_df.write_csv(
        "C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\diabetis_raw_analitics_full.csv")
    print(filtered_analitiques_diabetis_df)
    print("True END")

    print("PCA diabetis")
    pca_diabetis = Pca_Reshaper()
    dict_filtered_analitiques_diabetis_df_pca = pca_diabetis.m2v_imputer(filtered_analitiques_diabetis_df)
    filtered_analitiques_diabetis_df_pca = pca_diabetis.dict2pl(dict_filtered_analitiques_diabetis_df_pca)
    filtered_analitiques_diabetis_df_pca.write_csv(
        "C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\PCA\\diabetis_pca_analitics_full.csv")

    print("Going for control")
    pcs_analitiques = Pca_Reshaper()
    ids_no_diabetis = global_analitics_df.filter(~pl.col("idp").is_in(diabetis)).select(pl.col("idp")).unique()["idp"][
        :filtered_analitiques_diabetis_df_pca.height]
    dict_analitics_df = pcs_analitiques.m2v_imputer(global_analitics_df.filter(pl.col("idp").is_in(ids_no_diabetis)))
    filtered_analitics_df_pca = pcs_analitiques.dict2pl(dict_analitics_df)
    filtered_analitics_df_pca.write_csv("C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\PCA\\control_pca_analitics_full.csv")
    print(filtered_analitics_df_pca)
    print("Saving dataFrame")
