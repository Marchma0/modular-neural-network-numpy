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


# Define the Linear class
class Linear(Module):
    def __init__(self, input_dim, output_dim):
        self._parameters = {
            "weights": np.random.randn(input_dim, output_dim),
            "bias": np.zeros((1, output_dim))
        }

    def forward(self, x):
        return np.dot(x, self._parameters["weights"]) + self._parameters["bias"]

    def backward_update_gradient(self, input, delta):
        self._gradient = {
            "weights": np.dot(input.T, delta),
            "bias": np.sum(delta, axis=0, keepdims=True)
        }

    def backward_delta(self, input, delta):
        return np.dot(delta, self._parameters["weights"].T)
    
    def update_parameters(self, gradient_step=1e-3):
        self._parameters["weights"] -= gradient_step * self._gradient["weights"]
        self._parameters["bias"] -= gradient_step * self._gradient["bias"]
    
    def zero_grad(self):
        self._gradient = {
            "weights": np.zeros_like(self._parameters["weights"]),
            "bias": np.zeros_like(self._parameters["bias"])
        }


class Sequentiel(Module):
    def __init__(self, *modules):
        super().__init__()
        self.modules = list(modules)

    def add_module(self, module):
        self.modules.append(module)

    def forward(self, x):
        self._inputs = [x]
        for module in self.modules:
            x = module.forward(x)
            self._inputs.append(x)
        return x

    def backward_update_gradient(self, input, delta):
        for i in reversed(range(len(self.modules))):
            module = self.modules[i]
            module.backward_update_gradient(self._inputs[i], delta)
            delta = module.backward_delta(self._inputs[i], delta)

    def backward_delta(self, input, delta):
        for i in reversed(range(len(self.modules))):
            delta = self.modules[i].backward_delta(self._inputs[i], delta)
        return delta

    def update_parameters(self, gradient_step=1e-3):
        for module in self.modules:
            module.update_parameters(gradient_step)

    def zero_grad(self):
        for module in self.modules:
            module.zero_grad()
    
    




class Optim:
    def __init__(self, net, loss, eps=1e-3):
        self.net = net        # Le modèle (ex: Sequentiel)
        self.loss = loss      # Fonction de coût (ex: MSELoss)
        self.eps = eps        # Pas d’apprentissage

    def step(self, batch_x, batch_y):
        # Forward pass
        yhat = self.net.forward(batch_x)

        # Calcul de la loss
        loss_value = self.loss.forward(batch_y, yhat).mean()

        # Backward pass
        delta = self.loss.backward(batch_y, yhat)
        self.net.zero_grad()
        self.net.backward_update_gradient(batch_x, delta)

        # Mise à jour des paramètres
        self.net.update_parameters(self.eps)

        return loss_value  # Pour afficher ou traquer la loss si besoin




def SGD(self, X_train, y_train, loss_fn, optim, batch_size=32, epoch=100, verbose=True):
    nb_data = len(X_train)
    nb_batches = nb_data // batch_size
    if nb_data % batch_size != 0:
        nb_batches += 1

    lloss = []

    for i in range(epoch):
        perm = np.random.permutation(nb_data)
        X_shuffled = X_train[perm]
        y_shuffled = y_train[perm]

        batches_x = np.array_split(X_shuffled, nb_batches)
        batches_y = np.array_split(y_shuffled, nb_batches)
        loss_batch = 0
        for j in range(nb_batches):
            bx = batches_x[j]
            by = batches_y[j]
            #print(bx.shape, by.shape)
            loss = optim.step(bx, by)
            loss_batch += loss.mean()
        
        loss_batch = loss_batch / nb_batches
        if verbose:
            print(f"Epoch {i + 1}/{epoch} - Loss: {loss_batch}")
        lloss.append(loss_batch)

    return lloss