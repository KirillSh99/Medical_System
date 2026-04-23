import numpy as np


class MedicalMLP:
    def __init__(self, sex, weight, height, pack_cigarettes, gram_alcohol, chest_pain, back_pain):
        self.sex = sex
        self.weight = weight
        self.height = height
        self.pack_cigarettes = pack_cigarettes
        self.gram_alcohol = gram_alcohol
        self.chest_pain = chest_pain
        self.back_pain = back_pain
        self.W1 = np.load('W1.npy')
        self.W2 = np.load('W2.npy')

    @staticmethod
    def leaky_relu(x, alpha=0.01):
        return np.where(x > 0, x, alpha * x)

    def forward(self, X):
        hidden_layer_input = np.dot(X, self.W1)
        hidden_layer_output = MedicalMLP.leaky_relu(hidden_layer_input)
        output = np.dot(hidden_layer_output, self.W2)
        return output

    def get_result(self):
        X = np.array([[self.sex, self.weight, self.height, self.pack_cigarettes, self.gram_alcohol, self.chest_pain, self.back_pain]])

        X[0, 1] /= 200.0
        X[0, 2] /= 200.0
        X[0, 4] /= 1000.0

        y_pred = self.forward(X)

        return np.clip(y_pred[0, 0] * 33.0, 0, 33)
