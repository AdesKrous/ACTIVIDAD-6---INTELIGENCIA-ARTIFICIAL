import numpy as np

# Ejemplo hipotético: Implementación de un Perceptrón simple para aprender la función lógica AND
# Basado en el documento proporcionado, donde se describe un modelo con 2 neuronas de entrada y 1 de salida.

# Paso 1: Tabla de verdad para AND (conjunto de entradas y salidas esperadas)
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
Y = np.array([0, 0, 0, 1])

# Parámetros del modelo
num_inputs = 2  # Dos neuronas de entrada
learning_rate = 0.1  # Tasa de aprendizaje para actualizaciones
threshold = 0.4  # Umbral de activación ajustado
max_epochs = 100  # Límite de épocas

# Paso 2 y 3: Inicializar pesos sinápticos (w1, w2) y bias (b) aleatoriamente con valores pequeños
np.random.seed(42)  # Para reproducibilidad
weights = np.random.uniform(-0.1, 0.1, num_inputs)  # Pesos w1 y w2 pequeños
bias = 0.12  # Bias inicial

print("Pesos iniciales:", weights)
print("Bias inicial:", bias)

# Función de activación (Paso 4): Versión ajustada del escalón con umbral 0.4
def activation(net):
    return 1 if net > threshold else 0

# Función de entrenamiento
def train_perceptron():
    global weights, bias  # Declarar variables globales para modificarlas
    epoch = 0
    converged = False
    
    while not converged and epoch < max_epochs:
        converged = True
        print(f"\nÉpoca {epoch + 1}:")
        
        for i in range(len(X)):
            # Paso 5: Calcular la función de transferencia (net = w1*x1 + w2*x2 + b)
            net = np.dot(weights, X[i]) + bias
            
            # Paso 6: Calcular la salida de la red
            output = activation(net)
            
            # Paso 7: Comparar con salida esperada
            error = Y[i] - output
            
            # Si hay error (Paso 8: No satisface), actualizar pesos y bias
            if error != 0:
                converged = False
                weights += learning_rate * error * X[i]
                bias += learning_rate * error
                
            print(f"  Entrada: {X[i]}, Net: {net:.2f}, Salida calculada: {output}, Esperada: {Y[i]}, Error: {error}")
        
        epoch += 1
    
    if converged:
        print("\nEntrenamiento completado: El perceptrón ha aprendido la función AND.")
    else:
        print("\nNo convergió en el máximo de épocas.")
    
    return weights, bias

# Entrenar el modelo
final_weights, final_bias = train_perceptron()

print("\nPesos finales:", final_weights)
print("Bias final:", final_bias)

# Prueba final con todas las entradas
print("\nPruebas finales:")
for i in range(len(X)):
    net = np.dot(final_weights, X[i]) + final_bias
    output = activation(net)
    print(f"Entrada: {X[i]}, Salida: {output} (Esperada: {Y[i]})")

# Reflexión breve (Paso 10): En esta implementación, el perceptrón ajusta pesos mediante retroalimentación,
# similar a cómo un ingeniero de sistemas optimiza procesos inteligentes usando hardware como GPUs.