v3 = rerun with higher threshold for sensor noise
v4 = v3+data augmentation
v5 = v4+new data from Jan-Mar for open ocean + water data to balance the training model, as it was mostly seeing ice before and had a hard time differentiating water from ice
v6 = v5 but fixed for over 100% predictions and unbalanced data split whcih was based on size and not weight (amount of patches per scene)