import numpy as np

class Module(object):
    def __init__(self):
        self._parameters = None
        self._gradient = None

    def zero_grad(self):
        ## Annule gradient
        pass

    def forward(self, X):
        ## Calcule la passe forward
        pass

    def update_parameters(self, gradient_step=1e-3):
        ## Calcule la mise a jour des parametres selon le gradient calcule et le pas de gradient_step
        self._parameters -= gradient_step*self._gradient

    def backward_update_gradient(self, input, delta):
        ## Met a jour la valeur du gradient
        pass

    def backward_delta(self, input, delta):
        ## Calcul la derivee de l'erreur
        pass



class TanH(Module):
    def forward(self, x):
        self._output = np.tanh(x)
        return self._output

    def backward_update_gradient(self, input, delta):
        pass  # pas de paramètres → rien à faire

    def backward_delta(self, input, delta):
        # dérivée de tanh : 1 - tanh(x)^2
        return delta * (1 - self._output ** 2)

    def update_parameters(self, learning_rate):
        pass  # pas de paramètres → rien à faire

    def zero_grad(self):
        pass



class Sigmoide(Module):
    def forward(self, x):
        self._output = 1 / (1 + np.exp(-x))
        return self._output

    def backward_update_gradient(self, input, delta):
        pass  # pas de paramètres → rien à faire

    def backward_delta(self, input, delta):
        # dérivée de sigmoid : sigma(x)(1 - sigma(x))
        return delta * self._output * (1 - self._output)

    def update_parameters(self, learning_rate):
        pass  # pas de paramètres→ rien à faire

    def zero_grad(self):
        pass


class Softmax(Module):
    def forward(self, x):
        exp_x = np.exp(x - np.max(x, axis=1, keepdims=True))  # pour éviter le débordement
        self._output = exp_x / np.sum(exp_x, axis=1, keepdims=True)
        return self._output

    def backward_update_gradient(self, input, delta):
        pass  # pas de paramètres → rien à faire

    def backward_delta(self, input, delta):
        # dérivée de softmax (jacobienne complète) : s * (delta - somme(delta * s))
        s = self._output
        return s * (delta - np.sum(delta * s, axis=1, keepdims=True))

    def update_parameters(self, learning_rate):
        pass  # pas de paramètres → rien à faire

    def zero_grad(self):
        pass

    
