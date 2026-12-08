import numpy as np

class Loss(object):
    def forward(self, y, yhat):
        pass

    def backward(self, y, yhat):
        pass



class MSELoss(Loss):
    def forward(self, y, yhat):
        return np.mean((y - yhat) ** 2)

    def backward(self, y, yhat):
        return -2 * (y - yhat)/ y.size
        

class CrossEntropyLoss(Loss):
    def forward(self, y, yhat):
        return 1 - np.sum(y*yhat,axis=1)

    def backward(self, y: np.ndarray, yhat: np.ndarray): 
        return yhat - y


class LogSoftmaxCrossEntropy(Loss) :
    def forward(self, y, yhat):
        return np.log(np.sum(np.exp(yhat), axis=1) + 1e-100) - np.sum(y * yhat, axis=1)
    
    def backward(self, y, yhat):
        return np.exp(yhat) / np.sum(np.exp(yhat), axis=1).reshape((-1, 1)) - y
    
class BCELoss(Loss) :
    def forward(self, y, yhat):
        return - (y * np.log( yhat + 1e-20) + (1 - y) * np.log(1 - yhat + 1e-20))
    
    def backward(self, y, yhat):
        return ((1-y ) / (1 - yhat + 1e-20)) - (y / (yhat + 1e-20))