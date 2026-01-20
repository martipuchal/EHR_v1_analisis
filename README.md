# EHR

Per processar les mostres de EHR hem generat un env per poder instar tots els packets necessaris.
El interpreter ha estat construït amb conda sota el nom de *pyOld,* ja que funciona amb una versió antiga de python, la versió 3.8.20. 
## Analítiques

### Wide Format

Per transformar les analítiques a wide format. Passem de tindre una fila per cada analit a tenir cada analítica completa a les files. En el script també s'omplen els nulls amb zeros. Per evitar-ho s'ha de treure la funció i tornar a correr l'escript.

- **Open_EHR.py**


### Reshape

Els diferents pacients d'aquest estudi teen un nombre diferent d'analítiques. Per poder processar tots els individuus amb el mateix model el que farem és reduir la dimensionalitat de les dades. Per això farem una PCA dels diferents anàlits. El temps que s'ha fet l'analítica també s'inclourà en la PCA.

- **reshape.py**

En l'escript de reshape.py hem generat un objecte capaç de fer pca retornant un sol PC. Primer s'ha d'icianalitzar i tè incorporat un mètode que passant un DataFrame amb totes les analítiques és capaç de retornar un dicionari i amb el PC1 com a valor per cada id com a key al diccionari.

### Sample selection

Desenvoluparem els diferents models per predir la possibilitat d'arribar als 100 anys. Per aconseguir-ho farem un subset de les diferents patologies diagnosticades. Agafarem pacients amb multiples patologies mentre tinguin la del nostre interes.
Utilitzarem el *cim 10* per seleccionar la patologia desitjada. Començarem amb diabetis ja que els marcadors de la mateixa estan molt estudiats.
Per seleccionar els cim10 de la diabetis tipus 2 codi cim10 = **E11** utilitzarem:

- **Sample_selection.py**

### RF i XGB

Com a primer aproach al problema utilitzant el programa **reshape.py** imputarem les matris dels centenaris i no centenaris per obtindre matrius sense NA. I aplicarem models de RandomForest(RF) i XGBoost per poder veure algun partó dins d'aquestes analítiques despres es va aplicar una pca per redur la dimencionalitat de les dades. En el lloc on teniem multiples analitiques per pacients ara tenim un sol llistat de PC resultat de la PCA per poder-ho introduir en els models. Degut a la gran quantitat d'elements a imputar el model obté un AUC de **0.51**. El mètode es descarta per la impossibilitat de millorar els resultats.

- **random_forest_s.py**

### RF i XGB 2

A continuació s'ha buscat una forma de condensar els factors més importants d'una analítica sense haver de recórrer a pca i sense haver d'imputar tota la matriu. El que s'ha arribat és calcular la sd de certs anàlits, els que tenen un rol més important en el control de la diabetis per caracteritzar els individus amb la millor progressió. tambe s'ha introduit el numero d'analitiquesi el pendent de la regressió lineal de les diferents edats en què s'ha fet uan analítica per caracteritzar si hi ha algun període amb moltes analítiques. 

- **Preliminar_aproach.Rmd** <- un script per vectoritzar les matrius d'analítiques de cada individu
- **ML_cent_custom_vec.py** <- un script per analitzar amb mètodes de Machine Learning els diferents vectors.