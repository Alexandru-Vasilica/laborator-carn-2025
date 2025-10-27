# SVHN Experiment Report

## Introduction 

This report summarizes the experiments performed in the training of a VGG13 model on the SVHN dataset. The experiments are focused on the use of different data augmentation techniques and hyperparameter tuning without the modification of any of the model's architecture, so as to improve both performance and accuracy.

## Initial Experimentation

in the initial steps of the experiment, I sought to optimize the hyperparameters of the model. This was done using a Wandb sweep configuration with a bayesian search method ([sweep.yaml](./sweep.yaml)). Each experiment was ran for 30 epochs, using Cross Entropy loss as a cost function and a 20% validation set and the test accuracy was calculated for the weight configuration that achieved the best validation accuracy during the training.


The conclusions extracted regarding the optimum values for the hyperparameters are as follows:

- learning rate: ~0.005
- weight decay: ~0.0001
- optimizer: sgd
- momentum: 0.9
- betas: (0.9, 0.999)
- batch size: 64


## Experiment 1

### Summary

Following the results of the sweep, the first experiment sought to find a suitable configuration for a data augmentation pipeline. 

This experiment uses the following transformations:
- `Pad(padding=4, fill=0.5)` -> pading the image with 4 pixels on all sides with a value of 0.5
- `RandomAffine(degrees=0, translate=(0.1, 0.1))` -> random translation of the image
- `RandomCrop(size=32)` -> random crop of the image
- `RandomHorizontalFlip()` -> random horizontal flip of the image
- `RandomErasing(scale=(0.01, 0.15), value=0.5)` -> random erasing of a part of the image
- `Normalize(mean=(0.32768, 0.32768, 0.32768), std=(0.30221897, 0.2838716, 0.27933034))` -> normalize the image with the mean and standard deviation of the training dataset

It is important to note that the static transformations are only applied once and are cached in order to improve performance.

The pipeline also uses a `Cutmix` transformation with an alpha of 0.8. This allows the model to overlap parts of the image with other images, which helps the model to generalize better by giving it a way to measure its confidence in the prediction.



## Results

The experiment was run for 30 minutes on a P100 GPU on Kaggle and achieved a final test accuracy of 0.6296.

* [submission link](https://www.kaggle.com/code/alexandruvasilica/tema2-config5c8bceb0bd?scriptVersionId=270481037)

![validation accuracy plot](./charts/cutmix_val_acc.svg) 
![train loss plot](./charts/cutmix_train_loss.svg)

### Conclusions

This setup shows potential for improvement as the model's validation accuracy was still increasing in the last epochs and its training loss was yet to converge.

## Experiment 2

### Summary

The second experiment seeks to compare the performance of a different configuration of the data augmentation pipeline that uses a `Mixup` transformation instead of a `Cutmix` transformation.  Unlike CutMix, which replaces random patches between two images, MixUp combines them through linear interpolation at the pixel level, as well as interpolating their corresponding labels. This results in less abrupt transitions between classes and helps the model become more robust to label noise and overfitting.

### Results

The experiment was run for 30 minutes on a P100 GPU on Kaggle and achieved a final test accuracy of 0.63730.

* [submission link](https://www.kaggle.com/code/alexandruvasilica/tema2-config5c8bceb0bd?scriptVersionId=270473646)

![validation accuracy plot](./charts/mixup_val_acc.svg)
![train loss plot](./charts/mixup_train_loss.svg)

### Conclusions

The results show that the `Mixup` transformation is more effective than the `Cutmix` transformation in this case. The model's validation accuracy is higher and its training loss is more stable.


## Experiment 3

### Summary

Following the first two experiments this one seeks to achieve a more robust training pipeline while also tweaking for improved performance.The following changes were made:

* Added a `ColorJitter` transformation to the data augmentation pipeline to introduce more diversity in the training data.
* Added `Nesterov` momentum to the SGD optimizer in order to anticipate future gradients, leading to faster, smoother, and more stable convergence.
* Added basic test time augmentation (`TTA`) through translations of the images in order to improve the model's generalization.
* Added a `CosineAnnealingLR` scheduler to the optimizer in order to reduce the learning rate over time and reduce the risk of overfitting, allowing the optimizer to both explore new minima and refine existing ones.
* A `GradScaler` is used when the architecture is compatible during training to prevent gradient underflow when using lower-precision computations, allowing faster training and lower memory use without losing numerical stability or model accuracy.
* Worker threads were used in the data loaders to improve performance by speeding up runtime transformations.
* Used Cross-entropy with label smoothing reduces overconfidence by slightly softening one-hot labels, helping the model generalize better, resist noise, and avoid overfitting to specific classes.

### Results

The experiment was run for 40 minutes on a P100 GPU on Kaggle and achieved a final test accuracy of 0.6626.

* [submission link](https://www.kaggle.com/code/alexandruvasilica/tema2-config5c8bceb0bd?scriptVersionId=270823868)

![validation accuracy plot](./charts/ex3_val_acc.svg)
![train loss plot](./charts/ex3_train_loss.svg)

### Conclusions

The results show that the performance tweaks allowed the model to iterate trough more epoch during the training process while the test-time augmentation helped the model to generalize better, achieving a higher test accuracy then the one obtained on the validation set.


## Experiment 4

### Summary

This iteration tries to use the entire dataset during training instead of splitting it with a validation set. In order to prevent overfitting and regressions in performance during training, the process was also enhanced `EMA (Exponential Moving Average) weight`, a technique which maintain a smoothed version of the model’s parameters by controlling how much past parameters are used to update the current ones. 

The cost function was changed to use `KLDivLoss` which works better in combination with the `Mixup` transformation pushing the model to better recognize the distribution of each overlapping class instead of just pointing out the dominating label.



### Results

The experiment was run for 40 minutes on a P100 GPU on Kaggle and achieved a final test accuracy of 0.70220.

* [submission link](https://www.kaggle.com/code/alexandruvasilica/tema2-config5c8bceb0bd?scriptVersionId=271327274)

![train accuracy plot](./charts/ex4_train_acc.svg)
![train loss plot](./charts/ex4_train_loss.svg)


### Conclusions

The model achieved a strong balance between performance and accuracy, benefiting from the removal of the validation data loader, which freed additional worker threads for faster data loading. The use of EMA helped maintain stable test accuracy even during fluctuations in training accuracy, while the KLDivLoss objective function accelerated convergence toward an optimal solution by leveraging richer distributional information.