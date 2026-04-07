# CycleGAN-AdaIN: Unified Style Transfer and Scene Understanding

A comprehensive deep learning framework implementing CycleGAN and Adaptive Instance Normalization (AdaIN) for neural style transfer combined with semantic segmentation for architectural scene understanding. This work combines CycleGAN and Adaptive Instance Normalization (AdaIN) for image-to-image translation, with additional components for semantic understanding of indoor scenes through wall detection.

## Project Overview

This project explores and implements several state-of-the-art computer vision methodologies:

- Neural Style Transfer: Converting photographic images into artistic styles using learned feature transformations
- Unpaired Image-to-Image Translation: Implementing CycleGAN to learn bidirectional style mappings without requiring pixel-level paired training data
- Semantic Segmentation: Detecting and isolating architectural elements, specifically wall structures, from indoor scene images
- Dataset Engineering: Processing and curating indoor scene subsets from large-scale annotation datasets such as ADE20K

## Project Components

This project consists of three primary Jupyter notebooks for experimentation and model development, complemented by three specialized Python scripts for production inference and data processing tasks.

### Jupyter Notebooks

**adain.ipynb**

This notebook implements Adaptive Instance Normalization (AdaIN) for real-time style transfer. The implementation encompasses feature extraction from both content and style images using a pre-trained VGG-19 network, followed by adaptive feature alignment and reconstruction. The workflow includes image preprocessing, feature normalization, style transfer experimentation with various artistic inputs, and visual comparison of results. This approach enables efficient style transfer without requiring paired training data, making it suitable for interactive applications and diverse artistic rendering tasks.

**CycleGAN.ipynb**

This comprehensive notebook implements CycleGAN for unpaired image-to-image translation. The project develops complete bidirectional generator networks capable of learning style transformations between two domains (e.g., photographs to artistic paintings and vice versa) without paired examples. The implementation includes two generator networks with residual blocks for encoding-decoding architecture, two discriminators for adversarial training, cycle consistency loss to maintain image integrity, and a complete training pipeline with checkpointing and evaluation metrics. The notebook demonstrates training progression, loss visualization, and inference on both domain A and domain B conversions.

**semantic.ipynb**

This notebook focuses on semantic segmentation for understanding indoor scene composition. It implements or utilizes existing semantic segmentation models to analyze scene images from the ADE20K dataset with particular emphasis on identifying and visualizing architectural elements. The notebook includes model loading and inference, mask generation for specific object classes (particularly walls), visualization of segmentation results overlaid on original images, and analysis of segmentation accuracy. This component provides scene understanding capabilities that can be integrated with style transfer for context-aware image transformations.

### Python Scripts

**inference2.py**

This production-ready inference script provides a standalone tool for applying learned style transfer models to new images. The script defines a Generator network architecture identical to the training implementation, loads pre-trained model checkpoints, applies necessary image preprocessing (resizing to 256x256 pixels and normalization), performs inference on CPU or GPU, and saves the transformed output. The configuration section at the top allows users to specify checkpoint paths, input images, output filenames, and device selection. This script enables easy deployment of trained models for batch processing or integration into larger pipelines.

**subset.py**

This data preprocessing script handles dataset curation from the ADE20K Challenge Dataset. The script systematically filters images and annotations based on scene category metadata, selecting only indoor scenes matching predefined categories (bedroom, living room, kitchen, office, conference room, dining room, hotel room, corridor, and bathroom). It randomly samples a balanced subset of 1,500 images with corresponding semantic annotations and copies both image and annotation files to organized output directories. This preprocessing step ensures that model training focuses on relevant indoor scene data while maintaining data integrity and reproducibility.

**wall_mask.py**

This utility script generates binary segmentation masks for wall detection from ADE20K semantic annotations. The script processes all annotation images in the prepared dataset, extracts pixels corresponding to the wall class (class ID 1 in ADE20K), creates binary masks where wall pixels are set to 255 and background to 0, and saves the resulting masks to a dedicated output directory. These binary masks serve as ground truth for supervised learning tasks or as preprocessing for wall-aware image transformations and analysis. The script maintains consistent naming conventions between input annotations and output masks for seamless pipeline integration.

## Architectural and Methodological Details

Generator Architecture

The generator networks employ an encoder-decoder architecture with residual connections. The encoder consists of convolutional layers that progressively reduce spatial dimensions while increasing feature channels. The decoder mirrors this structure using transpose convolutions to restore original image dimensions. Residual blocks in the bottleneck preserve fine-grained details critical for maintaining image quality during style transfer. Each convolution is followed by instance normalization, which proves more effective than batch normalization for style transfer tasks due to independence from batch statistics.

Discriminator Architecture

The discriminator networks classify images as real or generated through a series of convolutional layers with progressive downsampling. The architecture uses leaky ReLU activations to provide gradient flow during adversarial training. The discriminator outputs binary probability scores indicating whether input images belong to the target domain.

Loss Functions and Training Strategy

The training objective combines multiple loss components: adversarial loss from discriminators, cycle consistency loss ensuring round-trip translation fidelity, and identity loss preserving color information. This multi-objective approach prevents mode collapse while maintaining semantic content and visual quality across domain transformations.

## Implementation Results and Dataset Details

Style Transfer Capabilities

The project successfully demonstrates style transfer across multiple artistic domains. The trained models can transform photographic images into target artistic styles including Monet paintings and other styles present in training datasets. The style transfer quality demonstrates effective feature alignment and realistic texture synthesis.

Results

The following images demonstrate the style transfer results achieved by the trained CycleGAN-AdaIN models:

![Style Transfer Result 1](result_img1.jpeg)

![Style Transfer Result 2](result_img2.jpeg)

ADE20K Dataset Subset

The project utilizes a curated subset of the ADE20K Challenge Dataset containing 1,500 indoor scenes with corresponding semantic annotations. The indoor scenes encompass diverse architectural environments including bedrooms, living rooms, kitchens, offices, conference rooms, dining rooms, hotel rooms, corridors, and bathrooms. Semantic annotations include 150+ object classes with particular focus on architectural elements such as walls, doors, windows, and furniture.

## General Usage and Execution

Running Style Transfer Inference

To apply the trained style transfer model to new images, the inference2.py script provides a straightforward interface. Users must first update the configuration variables at the beginning of the script:

- CHECKPOINT_PATH: Absolute path to the pre-trained model checkpoint file
- INPUT_IMAGE: Path to the image to be transformed
- OUTPUT_IMAGE: Desired output filename and location
- DEVICE: Selection of 'cpu' or 'cuda' for processing

After configuring these parameters, execute the script using: python inference2.py

Dataset Preparation Workflow

The complete dataset preparation pipeline consists of two sequential steps. First, execute subset.py to extract indoor scenes from the ADE20K dataset and create the balanced 1,500-image subset. Second, execute wall_mask.py to generate binary wall masks from the semantic annotations. This two-step process ensures data consistency and prepares the dataset for subsequent training or analysis tasks.

Pipeline Execution Order

For complete workflow execution, the recommended sequence is: (1) Run subset.py to curate and organize the dataset, (2) Run wall_mask.py to generate wall masks, (3) Utilize adain.ipynb and CycleGAN.ipynb notebooks for model training and experimentation, (4) Deploy trained models using inference2.py.

## Dataset Specifications

ADE20K Challenge Dataset Details

The project utilizes the ADE20K dataset, a large-scale benchmark containing densely annotated images for semantic understanding. The curated subset focuses exclusively on indoor scenes across six semantic categories.

Indoor Scene Categories

The subset includes nine indoor scene typologies: bedrooms, living rooms, kitchens, offices, conference rooms, dining rooms, hotel rooms, corridors, and bathrooms. This curated selection ensures semantic diversity while maintaining architectural coherence suitable for wall detection and style transfer applications.

Annotation Structure

Semantic annotations consist of pixel-level class labels encoded as grayscale images where pixel intensity values correspond to object class identifiers. Wall structures are identified by class ID 1. The complete annotation set includes 150+ distinct object classes encompassing structural elements, furniture, fixtures, and other scene components.

Subset Composition

The curated subset contains 1,500 images with corresponding semantic masks and derived wall masks. This subset size balances computational tractability with sufficient data diversity for effective model training.

## Installation and Environment Setup

Required Python Packages

PyTorch: Deep learning framework for model implementation
torchvision: Vision utilities including pre-trained models
Pillow: Image input/output operations
opencv-python: Advanced image processing operations
NumPy: Numerical computing support

Installation Instructions

Execute the following command to install all required packages: pip install torch torchvision pillow opencv-python numpy

## Technical Specifications and Requirements

Image Processing Pipeline

All images are processed at 256x256 pixel resolution through a standardized preprocessing pipeline. The pipeline includes resizing with aspect ratio preservation, conversion to RGB color space if necessary, normalization using mean [0.5, 0.5, 0.5] and standard deviation [0.5, 0.5, 0.5], and conversion to PyTorch tensor format. These preprocessing steps ensure consistency across training and inference phases.

Device Configuration and Performance

The project supports both CPU and GPU inference. CPU inference is suitable for deployment scenarios with limited hardware resources, while GPU acceleration through CUDA provides significant computational speedup. The device selection is configurable in inference2.py. GPU acceleration is recommended for batch processing and real-time applications.

Model Checkpoint Management

Trained models are saved as PyTorch checkpoint files containing complete state dictionaries for both generator and discriminator networks. Checkpoints include model weights, training history, and configuration parameters enabling resumption of training or deployment of production models. The checkpoint file checkpoint_epoch_20.pth contains the primary trained generator weights.

Key Implementation Parameters

Generator networks utilize 9 residual blocks in the bottleneck architecture. Reflection padding is employed to avoid artificial boundary artifacts during convolution operations. Instance normalization is applied following each convolutional layer, providing improved stability compared to batch normalization in unpaired translation tasks. The feature space dimensionality increases from 64 channels in early layers to 256 channels in the bottleneck, then decreases symmetrically during decoding.

## Dependencies and System Requirements

Required Libraries

The project requires PyTorch for deep learning operations, torchvision for model architectures and image utilities, PIL for image input/output operations, OpenCV for advanced image processing, and NumPy for numerical computations.

- CycleGAN: [Unpaired Image-to-Image Translation](https://arxiv.org/abs/1703.10593)
- AdaIN: [Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization](https://arxiv.org/abs/1703.06868)
- ADE20K: [A Large-Scale Annotated Database for Semantic Understanding of Scenes](http://groups.csail.mit.edu/vision/datasets/ADE20K/)

## References

Academic Papers and Resources

The CycleGAN methodology is based on the following publication: Jun-Yan Zhu, Taesung Park, Phillip Isola, and Alexei A. Efros. "Unpaired Image-to-Image Translation with Cycle-Consistent Adversarial Networks." IEEE International Conference on Computer Vision (ICCV), 2017.

The AdaIN methodology is based on: Xun Huang and Serge Belongie. "Arbitrary Style Transfer in Real-time with Adaptive Instance Normalization." IEEE International Conference on Computer Vision (ICCV), 2017.

The ADE20K dataset is documented in: Bolei Zhou, Hang Zhao, Xavier Puig, Sami Safdarifar, Albert Torralba, and Antonio Torralba. "Objects as Points." IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019.

## Project Information

This project represents a comprehensive exploration of advanced computer vision techniques combining generative models with semantic understanding. The integration of CycleGAN for unsupervised style transfer, AdaIN for efficient real-time transformation, and semantic segmentation for architectural element detection demonstrates practical applications of state-of-the-art deep learning methodologies.

Author: Computer Vision Final Project - Semester 6

Last Updated: April 2026
