"""Vérifie les dérivées de chaque module en les comparant à une dérivée numérique."""

import numpy as np
import pytest

from activation import Sigmoide, Softmax, TanH
from loss import BCELoss, LogSoftmaxCrossEntropy, MSELoss
from mod import Linear, Optim, Sequentiel, SGD
from utils import generate_training_data

rng = np.random.default_rng(0)
EPS = 1e-6


def numerical_grad(f, x):
    """Dérivée de la fonction scalaire f par rapport à chaque case de x."""
    grad = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        old = x[i]
        x[i] = old + EPS
        plus = f()
        x[i] = old - EPS
        minus = f()
        x[i] = old
        grad[i] = (plus - minus) / (2 * EPS)
    return grad


@pytest.mark.parametrize("make", [TanH, Sigmoide, Softmax])
def test_activation_backward_delta(make):
    module = make()
    x = rng.normal(size=(4, 5))
    weights = rng.normal(size=(4, 5))  # la perte testée est sum(sortie * weights)

    module.forward(x)
    analytic = module.backward_delta(x, weights)
    numeric = numerical_grad(lambda: np.sum(module.forward(x) * weights), x)
    assert np.allclose(analytic, numeric, atol=1e-6)


def test_linear_gradients():
    layer = Linear(3, 2)
    x = rng.normal(size=(5, 3))
    weights = rng.normal(size=(5, 2))
    loss = lambda: np.sum(layer.forward(x) * weights)

    layer.zero_grad()
    layer.backward_update_gradient(x, weights)
    for name in ("weights", "bias"):
        numeric = numerical_grad(loss, layer._parameters[name])
        assert np.allclose(layer._gradient[name], numeric, atol=1e-6)

    numeric_x = numerical_grad(loss, x)
    assert np.allclose(layer.backward_delta(x, weights), numeric_x, atol=1e-6)


@pytest.mark.parametrize("make, yhat", [
    (MSELoss, rng.normal(size=(4, 3))),
    (BCELoss, rng.uniform(0.1, 0.9, size=(4, 3))),
    (LogSoftmaxCrossEntropy, rng.normal(size=(4, 3))),
])
def test_loss_backward(make, yhat):
    loss = make()
    y = np.eye(3)[[0, 2, 1, 0]]  # classes en one-hot (aussi valables comme cibles 0/1)
    numeric = numerical_grad(lambda: np.sum(loss.forward(y, yhat)), yhat)
    assert np.allclose(loss.backward(y, yhat), numeric, atol=1e-5)


def test_sequentiel_gradients():
    net = Sequentiel(Linear(3, 4), TanH(), Linear(4, 2), Sigmoide())
    x = rng.normal(size=(5, 3))
    weights = rng.normal(size=(5, 2))
    loss = lambda: np.sum(net.forward(x) * weights)

    loss()
    net.zero_grad()
    net.backward_update_gradient(x, weights)
    for layer in (net.modules[0], net.modules[2]):
        numeric = numerical_grad(loss, layer._parameters["weights"])
        assert np.allclose(layer._gradient["weights"], numeric, atol=1e-6)


def test_training_reduces_loss():
    np.random.seed(0)
    x, y = generate_training_data(200)
    x = x / 10  # entrées entre 0 et 1 pour un pas d'apprentissage stable
    net = Sequentiel(Linear(1, 1))
    loss_fn = MSELoss()
    optim = Optim(net, loss_fn, eps=0.5)
    losses = SGD(net, x, y, loss_fn, optim, batch_size=20, epoch=200, verbose=False)
    assert losses[-1] < losses[0] / 10
    assert losses[-1] < 1.5  # le bruit des données a une variance de 1
