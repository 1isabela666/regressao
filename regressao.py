import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

print("=" * 50)
print("COMPARAÇÃO DE REGRESSÕES - PREÇO DE CASAS")
print("=" * 50)

# 1. CARREGAR DADOS
df = pd.read_csv('USA_Housing.csv')
df = df.drop(columns=['Address'])  # remove coluna inútil
print(f"Shape: {df.shape}")
print(df.head())

# 2. SEPARAR X (features) e y (preço)
X = df.drop(columns=['Price'])
y = df['Price']

# 3. DIVIDIR TREINO E TESTE
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. NORMALIZAR
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# MODELO 1: REGRESSÃO LINEAR
print("\n1. REGRESSÃO LINEAR")
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
print(f"   MAE: R${mae_lr:,.0f}")
print(f"   RMSE: R${rmse_lr:,.0f}")

# MODELO 2: REGRESSÃO POLINOMIAL (grau 2)
print("\n2. REGRESSÃO POLINOMIAL (grau 2)")
poly = PolynomialFeatures(degree=2)
X_train_poly = poly.fit_transform(X_train_scaled)
X_test_poly = poly.transform(X_test_scaled)

poly_reg = LinearRegression()
poly_reg.fit(X_train_poly, y_train)
y_pred_poly = poly_reg.predict(X_test_poly)

mae_poly = mean_absolute_error(y_test, y_pred_poly)
rmse_poly = np.sqrt(mean_squared_error(y_test, y_pred_poly))
print(f"   MAE: R${mae_poly:,.0f}")
print(f"   RMSE: R${rmse_poly:,.0f}")

# MODELO 3: RANDOM FOREST
print("\n3. RANDOM FOREST")
rf = RandomForestRegressor(n_estimators=100, random_state=42)
rf.fit(X_train_scaled, y_train)
y_pred_rf = rf.predict(X_test_scaled)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
print(f"   MAE: R${mae_rf:,.0f}")
print(f"   RMSE: R${rmse_rf:,.0f}")

# COMPARAÇÃO FINAL
print("\n" + "=" * 50)
print("COMPARAÇÃO FINAL")
print("=" * 50)

print(f"\n{'Modelo':<20} {'MAE':<15} {'RMSE':<15}")
print("-" * 50)
print(f"{'Regressão Linear':<20} R${mae_lr:>12,.0f}   R${rmse_lr:>12,.0f}")
print(f"{'Regressão Polinomial':<20} R${mae_poly:>12,.0f}   R${rmse_poly:>12,.0f}")
print(f"{'Random Forest':<20} R${mae_rf:>12,.0f}   R${rmse_rf:>12,.0f}")

# Melhor modelo
if mae_rf < mae_lr and mae_rf < mae_poly:
    print(f"\nMELHOR MODELO: RANDOM FOREST (menor erro)")

# GRÁFICO SIMPLES
plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.bar(['Linear', 'Polinomial', 'RF'], [mae_lr, mae_poly, mae_rf], color=['blue', 'orange', 'green'])
plt.ylabel('MAE (R$)')
plt.title('Comparação de Erro (MAE)')

plt.subplot(1, 2, 2)
plt.bar(['Linear', 'Polinomial', 'RF'], [rmse_lr, rmse_poly, rmse_rf], color=['blue', 'orange', 'green'])
plt.ylabel('RMSE (R$)')
plt.title('Comparação de Erro (RMSE)')

plt.tight_layout()
plt.savefig('comparacao.png')
plt.show()

print("\n" + "=" * 50)
print("CONCLUÍDO!")