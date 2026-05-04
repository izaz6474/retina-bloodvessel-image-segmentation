# Retinal Blood Vessel Segmentation Pipeline

Automating precision diagnostics for ophthalmic imaging using Convolutional Neural Networks.

## Project Overview

This project implements an end-to-end deep learning pipeline to automate the extraction of microscopic blood vessel networks from retinal fundus photographs (using the DRIVE dataset). 

Human retinas present severe imaging challenges: uneven camera flash lighting, distinct tissue pigmentation, and microscopic capillary structures. This tool ingests those raw, noisy images and outputs a mathematically clean binary mask (white vessels on a black background), achieving clinical-grade precision and saving human experts hours of manual annotation.

---

## The Pipeline Architecture

The system is built on PyTorch and operates in five distinct phases, engineered to handle severe class imbalances and suppress biological artifacts.

### Phase 1: Image Preprocessing (Lighting & Contrast)
Raw fundus images cannot be fed directly into a neural network due to central glare and deep edge shadows.
* **Grayscale Conversion:** Isolating the green channel, which provides the highest natural contrast for hemoglobin.
* **Gamma Correction (Gamma = 2.0):** Mathematically darkening the mid-tones to force faint vessels out of the shadows.
* **CLAHE (Contrast Limited Adaptive Histogram Equalization):** A local contrast booster. We strictly throttle the `clipLimit` to `2.0` to prevent the algorithm from hallucinating camera noise into visible background artifacts (speckling).

### Phase 2: Data Augmentation (Combating Overfitting)
With a highly constrained medical dataset (20 training images), we utilize the `albumentations` library to multiply our data and teach the network to recognize vessel textures rather than memorizing spatial locations.
* **Transformations:** Multi-axis flipping and 45-degree rotations.
* **Padding:** Applying `BORDER_CONSTANT` (absolute black) to perfectly mimic the circular boundary of a fundus lens.

### Phase 3: The U-Net Engine
The core prediction engine is a custom-built, symmetrical Convolutional Neural Network (U-Net) designed specifically for biomedical spatial mapping.
* **The Encoder:** Compresses the 512x512 image down to 32x32, forcing the network to learn the deep semantic branching patterns of the vascular tree.
* **The Decoder & Skip Connections:** Upsamples the matrix back to full resolution. To prevent blurry boundaries, high-resolution spatial maps from the Encoder are concatenated directly into the Decoder, resulting in pixel-perfect binary masks.

### Phase 4: Optimization & Asymmetric Loss
Retinal segmentation suffers from massive class imbalance: approximately 90% of the image is black background tissue. Standard metrics like Accuracy or ROC-AUC are mathematically deceptive here.
* **BCE + Dice Loss:** A hybrid loss function. Binary Cross Entropy stabilizes the pixel-wise gradients, while the Dice Loss forces the network to specifically maximize the overlap of the minority vessel class.
* **Dynamic Learning Rate:** Utilizing `ReduceLROnPlateau` to carefully settle into the global minimum.
* **Strict Checkpointing:** The model is only saved when it breaks its previous High Score on the unseen Validation Dice metric, preventing overfitting.

### Phase 5: Post-Processing & Clinical Validation
Deep learning is statistical; it occasionally predicts false-positive specks of noise or leaves 1-pixel gaps in continuous vessels. We apply deterministic Computer Vision filters to physically clean the final output:
* **Morphological Closing:** Bridges microscopic breaks to ensure vessels remain mathematically continuous tubes.
* **Connected Component Area Filtering:** Detects isolated islands of white pixels and automatically deletes any grouping smaller than 30 pixels. 

*Note: While Area Filtering incurs a microscopic mathematical penalty to the raw Dice score (dropping from ~0.7935 to ~0.7913 by deleting faint, disconnected capillary tips), it completely eradicates background hallucinations, resulting in a vastly superior, clinically readable diagnostic tool.*

---

## Future Enhancements

To push the evaluation metrics past the 0.82 Dice threshold, future iterations of this architecture will explore:
1. **Patch-Based Training:** Slicing images into thousands of 64x64 patches to exponentially increase the training volume.
2. **Pre-Trained Encoders:** Swapping the vanilla U-Net encoder for a ResNet-34 backbone pre-trained on ImageNet to leverage superior, generalized feature extraction.