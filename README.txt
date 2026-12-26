MNIST Handwritten Digit Recognition: scikit-learn vs. a Small Neural Network
 
A beginner-level machine learning project that compares classical models
(scikit-learn) with a small fully connected neural network (PyTorch) on the
MNIST dataset. The main goal is to learn how to read training curves, spot
overfitting, and reduce it with dropout and early stopping.
 
## Results at a glance
 
 Model | Train acc. | Validation acc. | Test acc. |
 Baseline (always predicts the most frequent digit) | 0.112 | 0.112 | not evaluated |
 Logistic Regression | 0.939 | 0.922 | 0.9241 |
 Random Forest (100 trees) | 1.000 | 0.967 | 0.9695 |
 MLP v1 (no regularization, 20 epochs) | 0.9970 | 0.9746 | not evaluated |
 MLP v2 (dropout 0.3 + early stopping, best epoch 10) | 0.9946 | 0.9792 | **0.9788** |
 
Notes:
- The test set is only used for a final check. No model or hyperparameter was
  changed based on test results.
- MLP v1 numbers are from the last (20th) epoch. Its best validation loss was
  at epoch 8 (validation accuracy 0.9749).
- Results come from a single run with a fixed random seed (42), so differences
  of a few tenths of a percent are within noise.
 
## Dataset
 
MNIST: 70,000 grayscale images of handwritten digits, 28x28 pixels, 10 classes
(0-9). It is loaded with `sklearn.datasets.fetch_openml("mnist_784")`.
 
- Original source: http://yann.lecun.com/exdb/mnist/
- UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/683/mnist
- Citation: *MNIST Database of Handwritten Digits* (1998). UCI Machine Learning
  Repository. https://doi.org/10.24432/C53K8Q
 
Split used in this project:
 
| Part | Size | Source |
|---|---|---|
| Train | 50,000 | random part of the original 60,000 training images (stratified) |
| Validation | 10,000 | the other random part of the original training images |
| Test | 10,000 | the original MNIST test set |
 
Pixel values are scaled from 0-255 to 0-1 by dividing by 255. This uses a
constant, so nothing is learned from the data and no information can leak from
the validation or test sets.
 
![Sample digits](sample_digits.png)
 
## Methodology
 
1. **Explore** the data: shapes, pixel range, class balance, sample images.
2. **Prepare** train / validation / test splits.
3. **scikit-learn models**: a dummy baseline, Logistic Regression
   (`max_iter=200`) and Random Forest (100 trees), compared on train and
   validation accuracy.
4. **Error analysis** of the selected sklearn model (Random Forest) on the
   test set: per-digit precision/recall, most frequent confusions, confusion
   matrix, misclassified images.
5. **Neural network** (PyTorch): `784 -> 256 -> 128 -> 10`, ReLU activations,
   Adam optimizer (lr = 1e-3), batch size 128, cross-entropy loss.
   - **v1**: no regularization, 20 epochs.
   - **v2**: dropout 0.3 after each hidden layer and early stopping
     (patience 5 on validation loss; the weights of the best epoch are restored).
6. **Final evaluation** of the selected model on the test set, once.
 
## Training curves and overfitting
 
**MLP v1 (no regularization).** Both losses fall during the first epochs. The
validation loss reaches its minimum of 0.0857 at epoch 8 and then rises to
0.1354 at epoch 20, while the training loss keeps falling (0.0172 at epoch 8,
down to 0.0094 at epoch 20) and training accuracy approaches 0.997. The model
keeps memorizing the training images without generalizing better, which is
the classic sign of overfitting. Validation accuracy stays almost flat during
this phase (0.9749 at epoch 8, 0.9746 at epoch 20): the loss rises because the
model becomes overconfident in its mistakes, not because it makes many more of
them.
 
![MLP v1 curves](training_curves.png)
 
**MLP v2 (dropout + early stopping).** The best validation loss improves from
0.0857 to 0.0720 (epoch 10). After that point the validation loss increases
only slightly (0.0780 at epoch 15, compared to 0.1105 for v1 at the same
epoch), and early stopping ended training at epoch 15. Validation accuracy at
the best epoch is 0.9792 and test accuracy is 0.9788, so validation and test
results agree closely.
 
![MLP v2 curves](training_curves_v2.png)
 
Dropout reduced overfitting but did not remove it: training accuracy at the
best epoch (0.9946) is still about 1.5 percentage points above validation
accuracy (0.9792).
 
## Error analysis (Random Forest, test set)
 
Random Forest was the best scikit-learn model, so it was analyzed in detail.
It reaches 0.970 accuracy on the test set (about 305 of 10,000 images wrong).
 
- Highest F1-scores: digit 1 (0.989) and digit 0 (0.982).
- Lowest F1-scores: digit 9 (0.954), digit 8 (0.958) and digit 3 (0.959).
- Most frequent confusions (true -> predicted): 7 -> 2 (20 times),
  9 -> 3 (16), 4 -> 9 (14), 9 -> 4 (13), 5 -> 3 (12). The 4 and 9 pair is
  confused in both directions.
 
![Confusion matrix](confusion_matrix_rf.png)
![Misclassified examples](misclassified_rf.png)
 
The error analysis was done for Random Forest only. A confusion matrix for the
neural network was not produced.
 
## Limitations
 
- Single run with one random seed: small differences between models are not
  statistically reliable.
- Hyperparameters (layer sizes, dropout rate, learning rate, number of trees)
  were not tuned.
- Logistic Regression printed a `ConvergenceWarning` at `max_iter=200`, so its
  result could improve slightly with more iterations.
- The validation set is a random part of the original training images, so
  images from the same writers may appear in both train and validation, while
  the test set was collected from different writers. This can make validation
  scores slightly optimistic.
- A fully connected network ignores the 2D structure of images. A convolutional
  neural network would likely do better.
 
## Project structure
 
| File | Purpose |
|---|---|
| `data.py` | Downloads MNIST and caches it locally |
| `prepare.py` | Scaling and train / validation / test split |
| `explore.py` | Data exploration and sample images |
| `sklearn_models.py` | Baseline, Logistic Regression, Random Forest (train / validation) |
| `evaluate_sklearn.py` | Test evaluation and error analysis for the sklearn models |
| `nn_pytorch.py` | Neural network v1 (no regularization) |
| `nn_pytorch_v2.py` | Neural network v2 (dropout + early stopping) and final test evaluation |
 
## How to run
 
```bash
pip install -r requirements.txt
 
python explore.py
python sklearn_models.py
python evaluate_sklearn.py
python nn_pytorch.py
python nn_pytorch_v2.py
```
 
The first run downloads MNIST (about 15 MB) and stores it in `mnist_cache.npz`.
In `nn_pytorch_v2.py`, the test set is only evaluated when
`EVALUATE_ON_TEST = True`; keep it `False` while experimenting.
 
## Environment
 
Python 3.12, NumPy, scikit-learn, matplotlib, PyTorch.
 