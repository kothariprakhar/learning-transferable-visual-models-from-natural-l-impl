# Learning Transferable Visual Models From Natural Language Supervision

State-of-the-art computer vision systems are trained to predict a fixed set of predetermined object categories. This restricted form of supervision limits their generality and usability since additional labeled data is needed to specify any other visual concept. Learning directly from raw text about images is a promising alternative which leverages a much broader source of supervision. We demonstrate that the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn SOTA image representations from scratch on a dataset of 400 million (image, text) pairs collected from the internet. After pre-training, natural language is used to reference learned visual concepts (or describe new ones) enabling zero-shot transfer of the model to downstream tasks. We study the performance of this approach by benchmarking on over 30 different existing computer vision datasets, spanning tasks such as OCR, action recognition in videos, geo-localization, and many types of fine-grained object classification. The model transfers non-trivially to most tasks and is often competitive with a fully supervised baseline without the need for any dataset specific training. For instance, we match the accuracy of the original ResNet-50 on ImageNet zero-shot without needing to use any of the 1.28 million training examples it was trained on. We release our code and pre-trained model weights at https://github.com/OpenAI/CLIP.

## Implementation Details

## 1. Brainstorming & Design Choices

When tasked with implementing CLIP (Contrastive Language-Image Pre-training), the primary challenge is replicating the massive scale of data and compute required by the original paper in a constrained environment (like Google Colab). 

**Architecture Choices:**
*   **Image Encoder:** I chose ResNet-50. The original CLIP paper utilizes both ResNets and ViTs. ResNet-50 is a standard, robust workhorse for computer vision. I use pre-trained weights (`IMAGENET1K_V2`) to ensure the model converges quickly within a notebook session. Training a vision backbone from scratch on CIFAR-10 is possible but less efficient for demonstrating the *multimodal* alignment logic.
*   **Text Encoder:** I selected DistilBERT. The original paper uses a modified Transformer. DistilBERT is lightweight and fast, making it ideal for Colab while retaining strong semantic understanding capabilities.
*   **Projection Head:** Both encoders feed into a projection head (Linear -> GELU -> Linear -> LayerNorm). This maps the high-dimensional backbone features (2048 for ResNet, 768 for DistilBERT) into a shared lower-dimensional embedding space (256 dim) where the contrastive loss is applied.

**Data Strategy:**
*   **The Problem:** The original dataset (WebImageText) is 400M private pairs. 
*   **The Solution:** I used **CIFAR-10** as a proxy. To create the "Natural Language Supervision," I generate captions dynamically (e.g., "a photo of a frog") during data loading. This ensures we have perfect Image-Text alignment to test the algorithm's mechanics.

## 2. Dataset & Tools

*   **Dataset:** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) via `torchvision.datasets`. It contains 60,000 32x32 color images in 10 classes.
*   **Libraries:**
    *   `PyTorch`: Core Deep Learning framework.
    *   `Transformers` (Hugging Face): For the DistilBERT tokenizer and text model.
    *   `Seaborn/Matplotlib`: For visualizing the similarity matrices and probability distributions.

## 3. Theoretical Foundation

### The Shift from Single-Modal to Multimodal
Traditional computer vision treats classification as a discrete N-way decision (Softmax over N classes). This forces the model to discard semantic information; "dog" and "cat" are just orthogonal vectors (Indices 3 and 4) with no inherent relationship.

CLIP proposes **Contrastive Learning** in a joint embedding space. The goal is to learn a multi-modal embedding space where the vector of an image of a dog is parallel to the vector of the text "a photo of a dog".

### Mathematical Formulation

Let a batch consist of $N$ (image, text) pairs. Let $I_i$ be the embedding of the $i$-th image and $T_j$ be the embedding of the $j$-th text.

1.  **Normalization:** We normalize vectors to lie on a hypersphere:
    $$ \hat{I}_i = \frac{I_i}{||I_i||}, \quad \hat{T}_j = \frac{T_j}{||T_j||} $$

2.  **Similarity Matrix:** We compute the cosine similarity between all pairs in the batch:
    $$ \text{logits}_{ij} = \hat{I}_i \cdot \hat{T}_j \cdot e^{\tau} $$
    Where $\tau$ is a learnable temperature parameter to scale the logits, sharpening the probability distribution.

3.  **Symmetric InfoNCE Loss:**
    The model must solve two classification tasks simultaneously:
    *   **Image-to-Text:** For a given image, which of the $N$ captions describes it?
        $$ L_{I \rightarrow T} = -\frac{1}{N} \sum_{i} \log \frac{\exp(\hat{I}_i \cdot \hat{T}_i / \tau)}{\sum_{j} \exp(\hat{I}_i \cdot \hat{T}_j / \tau)} $$
    *   **Text-to-Image:** For a given caption, which of the $N$ images does it describe?
        $$ L_{T \rightarrow I} = -\frac{1}{N} \sum_{j} \log \frac{\exp(\hat{T}_j \cdot \hat{I}_j / \tau)}{\sum_{i} \exp(\hat{T}_i \cdot \hat{I}_j / \tau)} $$
    
    **Total Loss:** $L = \frac{1}{2} (L_{I \rightarrow T} + L_{T \rightarrow I})$

## 4. Implementation Walkthrough

1.  **`CIFAR10CaptionDataset`:** This class wraps the standard CIFAR dataset. In `__getitem__`, it retrieves an image and its label index. It converts the label index to a string (e.g., "frog") and formats it into a sentence template ("a photo of a frog"). This simulates the raw text inputs CLIP expects.

2.  **`CLIPModel`:** This is the main container.
    *   It initializes `ImageEncoder` (ResNet) and `TextEncoder` (DistilBERT).
    *   It initializes two `ProjectionHead` modules. These are crucial; they project the incompatible dimensions of the encoders (2048 vs 768) into a common size (256).
    *   The `forward` method returns normalized embeddings.

3.  **`contrastive_loss`:** This function manually implements the InfoNCE loss described in the theory section. It computes the dot product of every text against every image. The targets are the diagonal indices (since the $i$-th text corresponds to the $i$-th image).

4.  **Zero-Shot Inference:** The `zero_shot_classification` function demonstrates the magic of CLIP. We do not retrain a classifier layer. Instead, we embed the image, embed prompt sentences for *every* possible class, and pick the sentence that has the highest cosine similarity to the image.

## 5. Expected Plots & Visuals

1.  **Training Loss Curve:** You will see the loss decrease over epochs. Since we use pre-trained backbones, convergence should be rapid (steep drop in the first epoch).
2.  **Similarity Matrix Heatmap:** This is the most diagnostic plot. You will see a square matrix ($N \times N$). A successful model will show a **bright diagonal line** (high values) and a dark background (low values). This visually confirms that the $i$-th image matches the $i$-th text better than any other text in the batch.
3.  **Zero-Shot Bar Chart:** The notebook displays an image (e.g., a horse) and a bar chart of probabilities. You should see the bar for "horse" (or the correct class) significantly higher than others, demonstrating that the model understands the visual concept via natural language prompts.

## Verification & Testing

The code provides a functional and well-structured implementation of the CLIP training strategy (Contrastive Language-Image Pre-training) using the PyTorch framework. 

### Strengths
- **Correct Contrastive Logic**: The implementation of the symmetric cross-entropy loss (InfoNCE) with a learnable temperature parameter (`logit_scale`) accurately reflects the core contribution of the CLIP paper.
- **Proper Normalization**: The embeddings are normalized (`F.normalize`) before computing the dot product, which is essential for cosine similarity-based contrastive learning.
- **Data Pipeline**: The `CIFAR10CaptionDataset` correctly handles text tokenization and formatting for the PyTorch DataLoader, ensuring tensors are properly batched.

### Deviations & Observations
- **Architecture Choice**: The original CLIP paper utilizes a decoder-only Transformer (like GPT) for the text encoder and a Vision Transformer (ViT) or ResNet for images. This implementation uses DistilBERT (encoder-only) and ResNet50. While this is a valid architectural substitution for a demonstration, it differs from the paper's exact specification.
- **Projection Head**: The original CLIP paper explicitly states using a **linear projection** to map features to the multi-modal embedding space. This implementation uses a non-linear projection head (Linear -> GELU -> Linear -> Residual -> LayerNorm). This style is more common in SimCLR or MoCo v2. While often effective, it is a deviation from the specific CLIP design.
- **Hardcoded Paths**: The dataset root is hardcoded to `./data`, which assumes write permissions in the working directory.

### Verdict
The code is logically sound and mathematically correct for the intended task of learning visual models from natural language supervision.