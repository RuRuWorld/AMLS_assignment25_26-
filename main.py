"""
AMLS BreastMNIST Classification Project
Main script that runs:
1. Exploratory Data Analysis (EDA)
2. Data Augmentation Visualization
3. RF (Task A)
4. CNN Model (Task B)
5. Model Comparison
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

np.random.seed(42)

# CONFIGURATION
DATA_PATH = 'Datasets/breastmnist.npz'
CLASS_NAMES = ['Benign', 'Malignant']


# 1. LOAD DATA
def load_data(data_path):
    print("Loading BreastMNIST Dataset...")
  
    data = np.load(data_path)
    
    train_images = data['train_images']
    val_images = data['val_images']
    test_images = data['test_images']
    train_labels = data['train_labels'].flatten()
    val_labels = data['val_labels'].flatten()
    test_labels = data['test_labels'].flatten()
    
    print(f" Train: {len(train_images)} samples")
    print(f" Val:   {len(val_images)} samples")
    print(f" Test:  {len(test_images)} samples")
    
    return (train_images, val_images, test_images, 
            train_labels, val_labels, test_labels)

# 2. EXPLORATORY DATA ANALYSIS (EDA)
def run_eda(train_images, val_images, test_images, 
            train_labels, val_labels, test_labels):
    print("\n" + "=" * 70)
    print("Exploratory Data Analysis (EDA)")
    print("=" * 70)
    
    total_samples = len(train_images) + len(val_images) + len(test_images)
    
    # Dataset Summary Table
    print("\n[1] Dataset Overview")
    print("-" * 50)
    print(f"{'Split':<15} {'Samples':>10} {'Percentage':>12}")
    print("-" * 50)
    print(f"{'Train':<15} {len(train_images):>10} {len(train_images)/total_samples*100:>11.1f}%")
    print(f"{'Validation':<15} {len(val_images):>10} {len(val_images)/total_samples*100:>11.1f}%")
    print(f"{'Test':<15} {len(test_images):>10} {len(test_images)/total_samples*100:>11.1f}%")
    print("-" * 50)
    print(f"{'Total':<15} {total_samples:>10} {'100.0%':>12}")
    
    # Image Properties 
    print("\n[2] Image Properties")
    print("-" * 50)
    print(f" Shape: {train_images[0].shape} (Height x Width)")
    print(f" Data type: {train_images.dtype}")
    print(f" Pixel range: [{train_images.min()}, {train_images.max()}]")
    
    # Class Distribution 
    print("\n[3] Class Distribution (Training Set)")
    print("-" * 50)
    train_counter = Counter(train_labels)
    for label, count in sorted(train_counter.items()):
        print(f"  {CLASS_NAMES[label]:<12} {count:>5} samples ({count/len(train_labels)*100:5.1f}%)")
    
    imbalance_ratio = max(train_counter.values()) / min(train_counter.values())
    print(f"  Imbalance ratio: {imbalance_ratio:.2f}:1")
    
    # Pixel Statistics
    print("\n[4] Pixel Statistics")
    print("-" * 50)
    print(f"{'Dataset':<12} {'Mean':>10} {'Std':>10} {'Min':>8} {'Max':>8}")
    print("-" * 50)
    for name, images in [('Train', train_images), ('Val', val_images), ('Test', test_images)]:
        print(f"{name:<12} {np.mean(images):>10.2f} {np.std(images):>10.2f} {np.min(images):>8} {np.max(images):>8}")
    
    # Plot 1: Label Distribution
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    fig.suptitle('Label Distribution Across Splits', fontsize=14, fontweight='bold')
    
    for ax, (name, labels) in zip(axes, [('Train', train_labels), ('Val', val_labels), ('Test', test_labels)]):
        counter = Counter(labels)
        colors = ['#2E86AB', '#E94F37']
        bars = ax.bar([CLASS_NAMES[0], CLASS_NAMES[1]], 
                      [counter[0], counter[1]], color=colors, alpha=0.8)
        ax.set_title(f'{name} Set (n={len(labels)})')
        ax.set_ylabel('Count')
        for bar, count in zip(bars, [counter[0], counter[1]]):
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                   f'{count}\n({count/len(labels)*100:.1f}%)', ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('eda_01_label_distribution.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: eda_01_label_distribution.png")
    
    # Plot 2: Sample Images
    fig, axes = plt.subplots(2, 6, figsize=(12, 5))
    fig.suptitle('Sample Images by Class', fontsize=14, fontweight='bold')
    
    benign_idx = np.where(train_labels == 0)[0][:6]
    malignant_idx = np.where(train_labels == 1)[0][:6]
    
    for i, idx in enumerate(benign_idx):
        axes[0, i].imshow(train_images[idx], cmap='gray')
        axes[0, i].axis('off')
        axes[0, i].set_title('Benign', fontsize=9)
    
    for i, idx in enumerate(malignant_idx):
        axes[1, i].imshow(train_images[idx], cmap='gray')
        axes[1, i].axis('off')
        axes[1, i].set_title('Malignant', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('eda_02_sample_images.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: eda_02_sample_images.png")
    
    return {
        'total_samples': total_samples,
        'imbalance_ratio': imbalance_ratio,
        'train_class_dist': train_counter
    }


# 3. DATA AUGMENTATION VISUALIZATION
def visualize_augmentation(train_images, train_labels):
    print("Data Augmentation Visualization")
    
    from skimage.transform import rotate
    
    def augment_rotation(image, angle_range=15):
        angle = np.random.uniform(-angle_range, angle_range)
        rotated = rotate(image, angle, mode='reflect', preserve_range=True)
        return rotated.astype(np.uint8)
    
    def augment_brightness_contrast(image, brightness_range=0.2, contrast_range=0.2):
        img_float = image.astype(np.float32) / 255.0
        brightness_factor = np.random.uniform(1 - brightness_range, 1 + brightness_range)
        img_float = img_float * brightness_factor
        contrast_factor = np.random.uniform(1 - contrast_range, 1 + contrast_range)
        mean = np.mean(img_float)
        img_float = (img_float - mean) * contrast_factor + mean
        img_float = np.clip(img_float, 0, 1)
        return (img_float * 255).astype(np.uint8)
    
    # Select samples
    benign_idx = np.where(train_labels == 0)[0][:3]
    malignant_idx = np.where(train_labels == 1)[0][:3]
    sample_indices = np.concatenate([benign_idx, malignant_idx])
    
    fig, axes = plt.subplots(3, 6, figsize=(14, 7))
    fig.suptitle('Data Augmentation Examples', fontsize=14, fontweight='bold')
    
    row_labels = ['Original', 'Rotated', 'Brightness/Contrast']
    
    for col, idx in enumerate(sample_indices):
        img = train_images[idx]
        label = CLASS_NAMES[train_labels[idx]]
        
        # Original
        axes[0, col].imshow(img, cmap='gray')
        axes[0, col].set_title(f'{label}\nOriginal', fontsize=9)
        axes[0, col].axis('off')
        
        # Rotated
        img_rot = augment_rotation(img)
        axes[1, col].imshow(img_rot, cmap='gray')
        axes[1, col].set_title('Rotated', fontsize=9)
        axes[1, col].axis('off')
        
        # Brightness/Contrast
        img_bc = augment_brightness_contrast(img)
        axes[2, col].imshow(img_bc, cmap='gray')
        axes[2, col].set_title('Brightness/Contrast', fontsize=9)
        axes[2, col].axis('off')
    
    plt.tight_layout()
    plt.savefig('eda_03_augmentation_examples.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("Saved: eda_03_augmentation_examples.png")


# 4. MODEL COMPARISON
def compare_models(rf_results, cnn_results):
    print("Model Comparison: Random Forest vs CNN")
    
    # Results table
    print("\n[Baseline Model Comparison]")
    print(f"{'Metric':<15} {'Random Forest':>18} {'CNN':>18}")
    
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
    rf_values = [rf_results['accuracy'], rf_results['precision'], 
                 rf_results['recall'], rf_results['f1']]
    cnn_values = [cnn_results['accuracy'], cnn_results['precision'],
                  cnn_results['recall'], cnn_results['f1']]
    
    for metric, rf_val, cnn_val in zip(metrics, rf_values, cnn_values):
        better = '←' if rf_val > cnn_val else '→' if cnn_val > rf_val else '='
        print(f"{metric:<15} {rf_val:>17.4f} {cnn_val:>17.4f}  {better}")
    
    # Comparison bar chart
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(metrics))
    width = 0.35
    
    bars1 = ax.bar(x - width/2, rf_values, width, label='Random Forest', color='#2E86AB', alpha=0.8)
    bars2 = ax.bar(x + width/2, cnn_values, width, label='CNN', color='#E94F37', alpha=0.8)
    
    ax.set_ylabel('Score')
    ax.set_title('Model Comparison: Random Forest vs CNN', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(metrics)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Add value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax.annotate(f'{height:.3f}',
                       xy=(bar.get_x() + bar.get_width()/2, height),
                       xytext=(0, 3), textcoords="offset points",
                       ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('comparison_rf_vs_cnn.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("\n Saved: comparison_rf_vs_cnn.png")


# 5. MAIN EXECUTION
def main():
    """Main function to run the entire pipeline"""
    # Step 1: Load Data 
    (train_images, val_images, test_images,
     train_labels, val_labels, test_labels) = load_data(DATA_PATH)
    
    # Step 2: EDA 
    eda_results = run_eda(train_images, val_images, test_images,
                          train_labels, val_labels, test_labels)
    
    # Step 3: Augmentation Visualization
    visualize_augmentation(train_images, train_labels)
    
    # Step 4: Run Random Forest (Task A) 
    print("Task A: Random Forest Model")

    from A.rf_model import run_rf_experiments
    rf_results = run_rf_experiments(
        train_images, val_images, test_images,
        train_labels, val_labels, test_labels
    )
    
    # Step 5: Run CNN (Task B)
    print("Task B: CNN Model")
    
    from B.cnn_model import run_cnn_experiments
    cnn_results = run_cnn_experiments(
        train_images, val_images, test_images,
        train_labels, val_labels, test_labels
    )
    
    # Step 6: Model Comparison
    compare_models(rf_results, cnn_results)

if __name__ == "__main__":
    main()
