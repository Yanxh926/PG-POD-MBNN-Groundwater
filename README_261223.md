# Groundwater head prediction with POD and a multi-branch neural network

This study uses 125 three-dimensional hydraulic head fields. POD is fitted only using the baseline, training, and mechanistic extreme cases; 15 validation cases are used for early stopping and random seed selection; 20 test cases are kept isolated throughout and used solely for final evaluation.

The benchmark models include random forest, gradient boosting decision tree, RBF least-squares support vector regression, a lightweight 1D CNN, and a plain MLP with the architecture 7-24-24-10.

The proposed method encodes three groups of inputs with distinct physical meanings: regional recharge, upstream and downstream river stages, and pumping rates of three wells. Residual connections and linear shortcuts of raw inputs are adopted at the fusion layer. The loss function constrains the head over the whole domain, the head within the AOI, and the spatial gradient of the water table simultaneously. Five candidates with different random initializations are trained, and only the best three are selected for ensemble learning based on the validation set; the test set is not involved in model or hyperparameter selection.

`predict_head_field.py` accepts seven physical inputs and outputs the complete 3D hydraulic head field of size 19 × 112 × 221, which can be further used to derive hydraulic gradients and velocity fields.
