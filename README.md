# Can an LSTM Listen Like a Transformer?
## Comparing LSTMs and Audio Spectrogram Transformers for Urban Sound Classification

## Introduction

Environmental Sound Classification (ESC) is the task of identifying sounds in audio recordings, such as sirens, dog barks, car horns, drilling, and street music. These recordings can contain background noise, overlapping sounds, and changing acoustic patterns, making reliable classification challenging.

This project compares two deep learning approaches for classifying environmental sounds using the **UrbanSound8K** dataset:

- **Custom Bidirectional LSTM:** a lightweight recurrent neural network trained from scratch to learn temporal patterns in audio features.
- **Audio Spectrogram Transformer (AST):** a transformer-based audio classifier initialized with pretrained weights and fine-tuned on UrbanSound8K.

The goal is to compare classification performance and consider the trade-offs between a compact recurrent model and a larger pretrained attention-based model. The experiments use the dataset's official 10-fold evaluation protocol to reduce the risk of data leakage between excerpts from the same source recording.

### Main Results

| Model | Mean Accuracy | Standard Deviation |
|---|---:|---:|
| Custom LSTM | 68.46% | 5.29% |
| Fine-tuned AST | 77.00% | 4.47% |

The AST achieved an **8.54 percentage-point improvement** in mean accuracy and outperformed the LSTM on every fold.

---

## Models

### 1. Custom Bidirectional LSTM

The LSTM is implemented in PyTorch and trained from scratch. It receives a log-mel spectrogram represented as a sequence of time frames and learns temporal dependencies in the sound.

The proposed model contains:

1. **Log-mel spectrogram input:** a sequence of 64-bin feature vectors, one for each audio frame.
2. **Multilayer bidirectional LSTM:** processes the sequence in forward and reverse temporal directions to capture information from both past and future frames.
3. **Temporal mean pooling:** averages the hidden representations across time to create a fixed-length audio representation.
4. **Dropout:** helps reduce overfitting during training.
5. **Fully connected classification layer:** maps the pooled representation to 10 class logits.
6. **Softmax (for interpretation):** converts logits to class probabilities. Training with standard cross-entropy uses logits directly.

#### LSTM Forward Pass

//

### 2. Audio Spectrogram Transformer (AST)

The AST is initialized from a pretrained audio model and fine-tuned for the ten UrbanSound8K classes.

Its forward pass is:

1. Convert the audio into a log-mel spectrogram compatible with the pretrained AST.
2. Divide the spectrogram into overlapping time-frequency patches.
3. Project patches into embedding vectors and add positional information.
4. Process the embeddings using a Transformer encoder with multi-head self-attention.
5. Use the classification-token representation as the learned audio representation.
6. Pass the representation through a classification head to obtain 10 class logits.

#### AST Forward Pass

//

### Parameter Counts

The project compares a custom LSTM trained from scratch with a pretrained AST fine-tuned for UrbanSound8K. Their parameter counts should be reported separately, distinguishing total parameters from trainable parameters.

| Model | Total Parameters | Parameter Sources |
|---|---:|---:|---|
| Custom LSTM | 594,442 | LSTM weights and biases, plus the classification layer |
| AST | 86,196,490 | Pretrained Transformer parameters and the task-specific classification head; indicate whether the backbone is fully or partially fine-tuned |

### Test Examples

Include two real examples from the held-out test fold(s): one correctly classified and one incorrectly classified. Use actual predictions from the final trained model.

| Example | True Class | Predicted Class | Outcome | Audio / Spectrogram |
|---|---|---|---|---|
| Successful example | TODO | TODO | Correct | TODO: link to sample or spectrogram |
| Unsuccessful example | TODO | TODO | Incorrect | TODO: link to sample or spectrogram |

For each example, briefly explain which acoustic patterns may have helped or confused the model. Do not select examples from the training data.

---

## Data

### Dataset Source

This project uses **UrbanSound8K**, a dataset of 8,732 labeled urban sound excerpts sourced from Freesound field recordings. Each clip is up to four seconds long and belongs to one of ten urban sound classes.

Dataset information and download instructions:
- [UrbanSound8K dataset and documentation](https://urbansounddataset.weebly.com/urbansound8k.html)
- Salamon et al. (2014), *A Dataset and Taxonomy for Urban Sound Research*

The dataset includes `metadata.csv`, which associates each audio file with its class label and predefined fold. Metadata also includes the original Freesound recording ID, excerpt start and end times, and salience.

### Dataset Summary

| Sound Class | Number of Clips |
|---|---:|
| Air conditioner | 1,000 |
| Car horn | 429 |
| Children playing | 1,000 |
| Dog bark | 1,000 |
| Drilling | 1,000 |
| Engine idling | 1,000 |
| Gun shot | 374 |
| Jackhammer | 1,000 |
| Siren | 929 |
| Street music | 1,000 |
| **Total** | **8,732** |

The dataset is not perfectly balanced. Car horn and gun shot have fewer examples than several other classes, which can affect class-specific performance.

The inspected audio files include **7,993 stereo clips and 739 mono clips**. Audio preprocessing standardizes channel count and sampling rate before feature extraction.

### Data Preprocessing and Augmentation

The planned preprocessing pipeline is:

1. Read each audio file and its label and fold assignment from the dataset metadata.
2. Decode the waveform, convert stereo audio to mono, and resample to a consistent sampling rate as required by the model.
3. Compute a 64-bin log-mel spectrogram using the short-time Fourier transform (STFT), mel-frequency mapping, and logarithmic scaling.
4. Apply **SpecAugment** during training by randomly masking frequency bands and time frames in the spectrogram.
5. Standardize input features using statistics calculated from training data only.
6. Pad or otherwise adapt shorter clips when required by the model input format.

SpecAugment encourages the model to learn robust acoustic patterns instead of depending on specific time frames or frequency bands. Augmentation and feature standardization should be applied without using held-out test data to estimate training statistics.

### Evaluation Split

UrbanSound8K provides ten predefined folds. We use **10-fold cross-validation**:

- Train on nine folds.
- Evaluate on the remaining fold.
- Rotate the held-out fold until each fold has been used for evaluation once.

The predefined fold structure keeps excerpts from the same original source recording within a single fold, reducing the risk of train/test leakage from related clips. This is more reliable than randomly splitting individual excerpts.

---

## Training

### Training Setup

| Model | Initialization | Optimizer | Loss |
|---|---|---|---|
| Custom LSTM | Trained from scratch | Adam | Standard cross-entropy |
| AST | Pretrained weights, fine-tuned | AdamW | Standard cross-entropy |

The learning rate, batch size, and number of epochs are selected using validation-based hyperparameter tuning and available computational resources. Early stopping may be used to reduce overfitting.

### Hyperparameter Tuning

Hyperparameters are selected based on validation performance rather than the held-out test fold. Relevant settings include:

- Learning rate
- Batch size
- Number of training epochs
- LSTM depth and hidden size
- Dropout rate
- AST fine-tuning settings


### Training Curve


![Training and validation loss curves](figures/training_curve.png)



---

## Results

### Evaluation Metrics

We evaluate classification performance using:

- **Accuracy:** fraction of all examples classified correctly.
- **Macro-F1:** F1 score averaged equally across classes, helping account for class imbalance.
- **Per-class precision and recall:** provide class-level insight into false positives and false negatives.
- **Confusion matrix:** shows which sound classes are frequently confused.

We also planned to compare loss curves, convergence, parameter counts, training time, and inference latency to understand the computational trade-offs.

### Quantitative Results

The final report provides the following 10-fold cross-validation accuracy results:

| Metric | Custom LSTM | AST |
|---|---:|---:|
| Mean Accuracy | 68.46% | 77.00% |
| Standard Deviation | 5.29% | 4.47% |
| Best Fold Accuracy | 76.18% | 83.72% |
| Worst Fold Accuracy | 59.83% | 71.36% |

The AST improved mean accuracy by **8.54 percentage points**. It also had lower fold-to-fold variation and performed better than the LSTM on all ten folds.


### Qualitative Analysis and Interpretation

The results suggest that the AST's self-attention mechanism can capture relationships across different time-frequency regions of a spectrogram, while the LSTM processes temporal features sequentially. The AST also benefits from pretrained representations learned from a much larger audio corpus, which may help it generalize from the relatively small UrbanSound8K dataset.

The LSTM still achieves 68.46% mean accuracy despite being trained from scratch. Its lighter architecture may be useful when compute, memory, or deployment resources are limited.

The AST's advantage should **not** be interpreted as proof that the Transformer architecture alone is superior: the AST was pretrained, whereas the LSTM was trained from scratch. Differences in initialization and available training data likely contribute to the performance gap.

### Why the Results Are Reasonable

UrbanSound8K contains short recordings with background interference, variable recording conditions, and an uneven distribution of classes. The strict fold-based evaluation is also more challenging than a random split because related excerpts cannot appear in both training and testing.

Under these conditions, the LSTM provides a useful lightweight baseline, while the AST's stronger average accuracy and more consistent fold performance are plausible given its attention-based architecture and pretrained representations.

---

## Numerical Stability: Planned vs. Completed Experiments

The original experimental plan included comparing standard cross-entropy with a numerically corrected formulation proposed in *A Fix for Softmax and Cross-Entropy* (2026), intended to address numerical issues associated with Softmax Collapse.

However, **numerically corrected cross-entropy was not implemented in the final experiments**. The reported results therefore compare the LSTM and AST using standard cross-entropy only. No conclusions can be drawn from this study about whether the corrected loss improves gradient accuracy, stability, convergence, or classification performance.

This remains a possible direction for future work, including experiments with FP32 and BF16 precision.

---

## Limitations and Future Work

- **Pretraining differences:** The AST uses pretrained weights while the LSTM is trained from scratch, so the experiment does not isolate architecture alone.
- **Limited computational resources:** Additional baselines and extensive hyperparameter searches were outside the scope of the project.
- **Numerically corrected loss:** The planned corrected cross-entropy experiment was not completed.
- **Dataset generalizability:** UrbanSound8K contains short clips from ten classes; results may not transfer to continuous audio, unseen sound categories, or more complex real-world environments.
- **Efficiency measurements:** Further measurements are needed to determine whether the AST's accuracy improvement justifies its additional computational requirements.

Potential future experiments include adding CNN, GRU, and alternative recurrent baselines; comparing architectures under equivalent pretraining conditions; implementing corrected cross-entropy; and evaluating on additional environmental audio datasets such as ESC-50.

---

## Ethical Considerations

Environmental sound classifiers may be used in public safety monitoring, smart-city noise analysis, wildlife research, or other applications involving continuous acoustic monitoring.

Such systems can introduce privacy risks if they record private conversations or are repurposed for surveillance without consent. Deployment should minimize unnecessary audio retention, protect recordings and derived data, and clearly communicate how acoustic monitoring is used.

Classification errors can also have serious consequences. False positives in threat-detection settings may trigger unnecessary emergency or law-enforcement responses, while false negatives may fail to identify a genuine hazard. The model should not be treated as a reliable standalone emergency-detection system without further testing, safeguards, and human oversight.

The dataset's limited set of ten categories, class imbalance, recording conditions, and background noise also constrain generalization. Performance on UrbanSound8K does not guarantee reliable operation in different locations or acoustic environments.

---

## Authors and Contributions

This project was completed by students in the Department of Computer Science at the University of Toronto.

| Author | Contribution |
|---|---|
| Danial Saljoughian-Esfahani | Configured the pretrained Audio Spectrogram Transformer (AST) and GPU environment,  managed the computational resources
required for fine-tuning, and documented the AST architecture and experiments |
| Arnav Nagzirkar | Established the shared code repository and logging
infrastructure, buildt a unified benchmarking harness to evaluate both models on standardized
metrics, aggregated the final results |
| Harsh Mehta | Managing the UrbanSound8K dataset, implementing log-mel feature extraction and
SpecAugment-style data augmentation |
| Alex Yang | Designed and implemented the lightweight LSTM architecture, performed hyperparameter
tuning on a dedicated validation set |

---

## References

1. Salamon, J., Jacoby, C., and Bello, J. P. (2014). *A Dataset and Taxonomy for Urban Sound Research.* [UrbanSound8K](https://urbansounddataset.weebly.com/urbansound8k.html)
2. Salamon, J., and Bello, J. P. (2017). *Deep Convolutional Neural Networks and Data Augmentation for Environmental Sound Classification.*
3. Kong, Q., et al. (2020). *PANNs: Large-Scale Pretrained Audio Neural Networks for Audio Pattern Recognition.*
4. Gong, Y., Chung, Y.-A., and Glass, J. (2021). *AST: Audio Spectrogram Transformer.*
5. Barua, S., et al. (2023). Comparative neural architecture approaches to UrbanSound8K classification.
6. Barron, J. T. (2026). *A Fix for Softmax and Cross-Entropy.* Included in the original experimental motivation; corrected cross-entropy was not used in the final experiments.

---

## Repository Setup

**TODO:** Add the project's actual environment and execution instructions, including:

- Python version
- Dependency installation command or `requirements.txt` / environment file
- Dataset download and expected directory structure
- Commands to preprocess data, train each model, and evaluate results
- Checkpoint locations and how to reproduce reported metrics

These implementation details were not included in the project report and should be filled in from the repository itself.
