import pandas as pd
import keras
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Flatten, Dense, Dropout
from sklearn.metrics import r2_score
import matplotlib.pyplot as plt

#importando os dados e criando a DataFrame
df = pd.read_excel('nome da planilha .xlsx')

#conferindo os dados
df

# definindo x e y
y = df['variavel alvo']
x = df.drop('variavel alvo', axis = 1)

#conferindo x
y


#conferindo y
y

# Estaística dos dados
y.describe()
x.describe()

# teste amostra  168 primeiras medições de radiação horária 

len(y)
y_base = y[:150]
plt.plot(y_base)
plt.ylabel('Historical')
plt.xlabel('Samples')
plt.show()

len(y_base)

#criando os lotes de treino e teste (70% treino, 30% teste)
x_treino, x_teste = x[0:32352], x[32352:]
y_treino, y_teste = y[0:32352], y[32352:]

#conferindo os lotes
x_treino.shape
x_teste.shape
y_treino.shape
y_teste.shape

#criando a estrura da RNA
from keras.models import Sequential

modelo = Sequential()
modelo.add(Dense(units=12, activation='sigmoid', input_dim=2))
modelo.add(Dense(units=12, activation='sigmoid'))
modelo.add(Dropout(0.2))
modelo.add(Dense(units=12, activation='sigmoid'))
modelo.add(Dense(units=12, activation='sigmoid'))
modelo.add(Dense(units=1, activation='linear'))

#conferindo a estrutura da RNA
modelo.summary()

#definindo as métricas do modelo
modelo.compile(loss='mse', optimizer='Adam', metrics=['mae'])

#rodando o modelo
resultado = modelo.fit(x_treino, y_treino, epochs=50, batch_size=32, validation_data=(x_teste, y_teste))

def plot_history(history):
  hist = pd.DataFrame(resultado.history)
  hist['Epoch'] = history.epoch

#Plotando MSE por época
  plt.plot(resultado.history['loss'])
  plt.plot(resultado.history['val_loss'])
  plt.title('')
  plt.ylabel('Mean Squared Error [MSE]')
  plt.xlabel('Epoch')
  plt.yscale('log')
  plt.legend(['Training Error', 'Test Error'])
  plt.show()

#plotando MAE por época
 plt.plot(resultado.history['mae'])
 plt.plot(resultado.history['val_mae'])
 plt.title('')
 plt.ylabel('Mean Absolute Error [MAE]')
 plt.xlabel('Epoch')
 plt.yscale('log')
 plt.legend(['Training Error', 'Test Error'])
 plt.show()

#resultados por épocas
hist = pd.DataFrame(resultado.history)
hist['epoch'] = resultado.epoch
hist.tail()

#plotando o resultado da Função de Custo
#dados estatísticos por época
hist.describe()

#verificando as previsões
modelo.predict(x)


# Plotar 168 primeiras amostras das previsões 

y_previsto = modelo.predict(x)[:150]
plt.plot(y_previsto)
plt.ylabel('Predict')
plt.xlabel('Samples')
plt.show()

len(y_previsto)
len(modelo.predict(x))

plt.plot(y_base)
 plt.plot(y_previsto)
 plt.title('')
 plt.ylabel('Normalized Values')
 plt.yscale('log')
 plt.xlabel('Hour')
 plt.legend(['Historical', 'Predicted'])
 plt.show()

#Plotando a regressão dados/previsão
plt.scatter(modelo.predict(x),y, color = 'blue', label = ('Data'), facecolors='none', edgecolors='b')
plt.xlabel('Predicted')
plt.ylabel('Historical')
plt.title('y = 1.04x + 0.036')  # com posse dos dados da reta
plt.legend(loc='best')
_ = plt.plot([0.4,1.3],[0.4,1.3], color = 'red')
plt.show()

#biblioteca de estatística
import numpy as np
import scipy.stats as st

np.std(modelo.predict(x))

# calculando o erro padrao
erro_padrao = 0.1988/(42216**0.5) # desvio padrao dividido por raiz de n

# calculando graus de liberdade
n = 42216 - 1

n

# teste intervalo de confiança 95%

#desvio padrao = 0.2006
#observações = 42216
#média = 1.0178
#Nível de confiança = 95%
#graus de liberdade = 42215

# criando o intervalo
amostra = st.t.interval(confidence=0.95, df=n, loc=1.0178, scale=erro_padrao)

amostra #retorna limite inferior e superior

np.mean(modelo.predict(x))

np.std(modelo.predict(x))

np.max(modelo.predict(x))

np.min(modelo.predict(x))

q1 = np.percentile(modelo.predict(x), 25)
q1

q2 = np.percentile(modelo.predict(x), 50)
q2

q3 = np.percentile(modelo.predict(x), 75)
q3

#criando a regressão linear do modelo
from sklearn.linear_model import LinearRegression
modelo = LinearRegression()

#deinindo os lotes de teste
modelo.fit(x_treino, y_treino)

#calculando o R2 para o treino
score = modelo.score(x_treino,y_treino)
print(f'Coeficiente R^2: {score:.4f}')

#calculando o R2 para o teste
modelo = LinearRegression()

#definindo os lotes de teste
modelo.fit(x_teste, y_teste)

#calculando o R2 do teste
score = modelo.score(x_teste,y_teste)
print(f'Coeficiente R^2: {score:.4f}')

#extraindo a equação da reta
lr = LinearRegression()
lr.fit(x_teste, y_teste)

LinearRegression()
c=lr.intercept_
m=lr.coef_
print('Intercept of the model:',lr.intercept_)
print('Coefficient of the line:',lr.coef_)

print("y =",m[0],"x +",c)
