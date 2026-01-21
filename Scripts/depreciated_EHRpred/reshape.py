# Libs
import polars as pl
import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer

# Path
Data_folder = "C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\"


# Fun


# Cons
class Pca_Reshaper:
    def __init__(self):
        self.pca = PCA(n_components=1)
        self.dimRed_analitiques_dicc = {}

    def m2v(self, df: pl.DataFrame):
        total = len(df.select(pl.col("idp")).unique()["idp"])
        for i, sample_id in enumerate(df.select(pl.col("idp")).unique()["idp"]):
            l = np.array(df.filter(pl.col("idp")==sample_id).drop("idp"))
            self.dimRed_analitiques_dicc[sample_id] = [int(n) for n in self.pca.fit_transform(l.T)]

            if self.pca.explained_variance_ratio_ < 0.7:
                print(sample_id, self.pca.explained_variance_ratio_)
            print(f'S\'han completat {i} de {total} pacients')
        return self.dimRed_analitiques_dicc

    def m2v_imputer(self, df: pl.DataFrame):
        print("Imputation")
        total = len(df.select(pl.col("idp")).unique()["idp"])

        zero_df = pl.DataFrame(np.zeros((1, df.width), dtype=np.float64), schema=df.schema)
        df_with_zero = pl.concat([df, zero_df], how="vertical")

        for i, sample_id in enumerate(df_with_zero.select(pl.col("idp")).unique()["idp"]):
            imputer = KNNImputer(n_neighbors=2, keep_empty_features = True)
            l = np.array(imputer.fit_transform(df_with_zero.filter(pl.col("idp") == sample_id).drop("idp")))
            ar = [int(n) for n in self.pca.fit_transform(l.T)]
            self.dimRed_analitiques_dicc[sample_id] = ar

            if self.pca.explained_variance_ratio_ < 0.7:
                print(sample_id, self.pca.explained_variance_ratio_)
            print(f'S\'han completat {i+1} de {total} pacients')
        return self.dimRed_analitiques_dicc


    @staticmethod
    def dict2pl(sample_dict):
        analit_df = pl.DataFrame(np.array(list(sample_dict.values())))
        complete_df = analit_df.with_columns(pl.Series("idp", list(sample_dict.keys())))

        return complete_df



if "__main__" == __name__:
    compress_analitics_df = pl.read_csv(Data_folder + "diabetis_raw_analitics_full.csv")
    pcas = Pca_Reshaper()

    dict = pcas.m2v(compress_analitics_df)
    print(compress_analitics_df)
    polars_df = pcas.dict2pl(dict)
    print(polars_df)
