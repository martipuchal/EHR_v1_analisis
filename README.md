# EHR

Per processar les mostres de EHR hem generat un env per poder instar tots els packets necessaris.
El interpreter ha estat construit amb conda sota el nom de *pyOld* ja que funciona amb una versió antiga de python, la versió 3.8.20. 
## Analítiques

### Wide Format

Per trnasformar les analítiques a wide format. Passem de tindre una fila per cada analit a tenir cada analitica completa ales files. En el script tambe s'oplen els nulls amb zeros. Per evitar-ho s'ha de treure la funció i tornar a correr l'escript.

- **Open_EHR.py**