"""The regression network. Hyperparameters are from the paper, Section 4.

Two hidden layers, then a residual block of two more. 250 ReLU units per layer,
He initialisation, single non-negative output.

Check for a born-dead network at init: if it outputs zero for every training
sample the gradient is zero and it will never train. Reseed and retry. About
5% of their networks came up this way.
"""
