"""Supervised regression on (state, remaining_cost).

Adam, learning rate 1e-4, MSE loss, early-stop patience 100, 90/10 train/val
split. Batch 64 on the small tier, 512 on the large one.
"""
