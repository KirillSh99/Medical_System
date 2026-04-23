import numpy as np


def leaky_relu(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)


def leaky_relu_derivation(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)


def forward(X, W1, W2):
    hidden_layer_input = np.dot(X, W1)
    hidden_layer_output = leaky_relu(hidden_layer_input)
    output = np.dot(hidden_layer_output, W2)
    return hidden_layer_output, output


def backward(X, y, hidden_layer_input, hidden_layer_output, output, W1, W2, learning_rate):
    error = y - output
    output_layer_adjustments = error

    hidden_layer_error = np.dot(output_layer_adjustments, W2.T)
    hidden_layer_adjustments = hidden_layer_error * leaky_relu_derivation(hidden_layer_output)

    W2 += learning_rate * np.dot(hidden_layer_output.T, output_layer_adjustments)
    W1 += learning_rate * np.dot(X.T, hidden_layer_adjustments)

    return W1, W2


def generate_data(len_num):
    col1 = np.random.randint(0, 2, size=(len_num, 1))
    col2 = np.random.uniform(40, 200, size=(len_num, 1))
    col3 = np.random.uniform(90, 200, size=(len_num, 1))
    col4 = np.random.randint(0, 11, size=(len_num, 1)) * 0.5
    col5 = np.random.uniform(0, 1000, size=(len_num, 1))
    col6 = np.random.randint(0, 2, size=(len_num, 1))
    col7 = np.random.randint(0, 2, size=(len_num, 1))

    X = np.hstack([col1, col2, col3, col4, col5, col6, col7])
    y = np.zeros((len_num, 1))

    for i in range(len_num):
        k = 0

        if col1[i] == 0:
            k += 3

        excess = col2[i] - (col3[i] - 100)
        if excess > 0:
            weight_points = int(excess.item() // 10)
            if weight_points > 10:
                weight_points = 10
            k += weight_points

        k += min(5, col4[i] / 0.5)

        k += min(5, col5[i] // 100)

        if col6[i] == 1:
            k += 5

        if col7[i] == 1:
            k += 5

        y[i] = k

    combined = np.hstack([X, y])
    np.savetxt('my_data', combined, delimiter=',', fmt='%.6f')
    print(f"Данные успешно записаны в {'my_data'}")

    X[:, 1] = X[:, 1] / 200.0
    X[:, 2] = X[:, 2] / 200.0
    X[:, 4] = X[:, 4] / 1000.0

    return X, y/33


def initialize_weights(input_size, hidden_size, output_size):
    np.random.seed(42)
    W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2 / input_size)
    W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2 / hidden_size)
    return W1, W2


def train(X_train, y_train, epochs, learning_rate, hidden_size):
    input_size = X_train.shape[1]
    output_size = y_train.shape[1]

    W1, W2 = initialize_weights(input_size, hidden_size, output_size)

    for epoch in range(epochs):
        hidden_layer_input = np.dot(X_train, W1)
        hidden_layer_output, output = forward(X_train, W1, W2)
        W1, W2 = backward(X_train, y_train, hidden_layer_input, hidden_layer_output, output, W1, W2, learning_rate)

        if epoch % 500 == 0:
            loss = np.mean((y_train - output)**2)
            print(f"Эпоха {epoch}, Ошибка: {loss:.5f}")

    return W1, W2


X_train, y_train = generate_data(2000)
X_test = np.array([
    [0, 79 / 200.0, 179 / 200.0, 0.5, 0 / 1000.0, 0, 1],
    [1, 83 / 200.0, 180 / 200.0, 0, 100 / 1000.0, 1, 1],
    [0, 90 / 200.0, 180 / 200.0, 1, 250 / 1000.0, 0, 0],
    [0, 100 / 200.0, 180 / 200.0, 2, 500 / 1000.0, 1, 1]
])

hidden_size = 22
epochs = 10000
learning_rate = 0.0001

W1, W2 = train(X_train, y_train, epochs, learning_rate, hidden_size)
np.save('W1.npy', W1)
np.save('W2.npy', W2)

_, y_pred = forward(X_test, W1, W2)
print("\nPredict:")
print(y_pred*33)