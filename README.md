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