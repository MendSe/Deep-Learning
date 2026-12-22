# Deep Learning for Computer Vision

This repository collects my deep learning coursework on image classification and object localization. The exercises progress from implementing backpropagation in NumPy to fine-tuning a pretrained ResNet-18 in PyTorch to identify cats and dogs and locate their heads.

## Exercises and results

The first two exercises use a three-class subset of CIFAR-10 (bird, cat, and deer). The third uses all ten classes for classification and a separate dataset for localization. Results below come from the saved notebook runs.

| Notebook | Task | Model | Result |
| --- | --- | --- | --- |
| [01 · Linear classifiers](Ex1/ex1.ipynb) | CIFAR-10, 3 classes | Multiclass perceptron / softmax regression | 46.7% / 48.8% test accuracy |
| [02 · Neural networks](Ex2/ex_2.ipynb) | CIFAR-10, 3 classes | Three-layer fully connected network | 60.6% test accuracy |
| [03 · Part A](Ex3/HW3.ipynb) | CIFAR-10, 10 classes | Convolutional neural network | 79.71% test accuracy |
| [03 · Part B](Ex3/HW3.ipynb) | Cat and dog classification and head localization | ResNet-18 with classification and bounding box regression heads | 0.6212 mean validation IoU |

## Selected experiments

### From linear models to neural networks

The [NumPy implementation](Ex1/linear_models.py) includes loop-based and vectorized versions of softmax cross-entropy. I compared their outputs and checked the analytical gradients against finite differences before training.

The fully connected network improved test accuracy by **11.8 percentage points** over softmax regression on the three-class task. I also varied the training set size and repeated training with three random seeds. Across those seeds, validation macro-F1 averaged 0.618 with a sample standard deviation of 0.019.

### How does dropout affect generalization?

On the full CIFAR-10 dataset, the CNN reached **79.71% test accuracy** after 10 epochs with dropout (`p = 0.3`). Removing dropout increased training accuracy but lowered test accuracy to 77.50%. A confusion matrix showed that cats and dogs were the most frequently confused pair, accounting for 293 errors across both directions.

### Does fine-tuning help localization?

I compared two ways to train the ResNet-18 model. One kept the pretrained backbone frozen and trained only the two prediction heads. The other also fine-tuned the backbone. At the end of epoch 3, the models had identical classification accuracy but differed in how closely their predicted boxes overlapped the annotated heads.

| Training strategy | Validation accuracy | Mean validation intersection over union (IoU) |
| --- | ---: | ---: |
| Frozen backbone | 99.37% | 0.3823 |
| Fine-tuned backbone | 99.37% | 0.4802 |

The fine-tuned model reached its best mean IoU of **0.6212** at epoch 19 across 158 validation images. It correctly classified the animal in all three of its worst localization examples, even though two predicted boxes missed the head entirely.

## Running the notebooks

The notebooks include saved plots and metrics for review on GitHub. To rerun the experiments, open the notebooks in Google Colab. A GPU is recommended for Exercise 3.

- **Exercise 1** — Make [linear_models.py](Ex1/linear_models.py) available in the runtime before the first import. If using Google Drive, update the project folder and file watcher paths to match your copy.
- **Exercise 2** — Run the cells in order. The training and save cells generate the weights and hyperparameter results used by the restore cells.
- **Exercise 3** — Part A downloads CIFAR-10. Part B requires the course-provided `data_hw3/` folder containing `dataloader.py` and `animals/`. These files are excluded from the repository. Set `project_path` to the folder's location in Google Drive.
