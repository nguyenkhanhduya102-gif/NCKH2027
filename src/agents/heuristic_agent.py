import numpy as np


class HeuristicController:
    
    def __init__(self, threshold_low=0.4, threshold_high=0.6):
        self.threshold_low = threshold_low
        self.threshold_high = threshold_high
        self._price_min = None
        self._price_max = None
    
    def fit(self, prices):
        self._price_min = np.min(prices)
        self._price_max = np.max(prices)
    
    def get_action(self, obs, price, load, SoC):
        if self._price_min is None or self._price_max is None:
            norm_price = 0.5
        else:
            norm_price = (price - self._price_min) / (self._price_max - self._price_min + 1e-8)
        
        if norm_price < self.threshold_low and SoC < 0.95:
            return -0.8
        
        if norm_price > self.threshold_high and SoC > 0.05:
            return 0.8
        
        return 0.0
    
    def predict(self, obs):
        SoC = obs[0]
        price = obs[5] * 10000.0
        load = obs[6]
        
        if SoC < 0.95:
            if price < 2050:
                return np.array([-0.5])
        if SoC > 0.05:
            if price > 2980:
                return np.array([0.5])
        
        return np.array([0.0])
