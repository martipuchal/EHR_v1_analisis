# Libs
import polars as pl
import numpy as np
from sklearn.decomposition import PCA

# Path
Data_folder = "C:\\Users\\MPB\\Desktop\\EHR_pred\\Data\\Raw\\"


# Fun


# Cons


class pca_reshaper:
    def __init__(self):
        self.pca = PCA(n_components=1)
        self.dimRed_analitiques_dicc = {}

    def m2v(self, df: pl.DataFrame):
        for sample_id in df.select(pl.col("idp")).unique()["idp"]:
            l = np.array(df.filter(pl.col("idp")==sample_id).drop("idp"))
            self.dimRed_analitiques_dicc[sample_id] = [int(n) for n in self.pca.fit_transform(l.T)]

            if self.pca.explained_variance_ratio_ < 0.7:
                print(sample_id, self.pca.explained_variance_ratio_)

        return self.dimRed_analitiques_dicc

    @staticmethod
    def dict2pl(sample_dict):
        analit_df = pl.DataFrame(np.array(list(sample_dict.values())))
        complete_df = analit_df.with_columns(pl.Series("idp", list(sample_dict.keys())))

        return complete_df



if "__main__" == __name__:
    compress_analitics_df = pl.read_csv(Data_folder + "diabetis_raw_analitics_full.csv")
    pcas = pca_reshaper()

    dict = pcas.m2v(compress_analitics_df)
    print(compress_analitics_df)
    polars_df = pl.DataFrame(np.array(list(dict.values())))
    polars_df = polars_df.with_columns(pl.Series("idp", list(dict.keys())))
    print(polars_df)
