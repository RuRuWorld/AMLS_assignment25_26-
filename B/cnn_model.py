import numpy as np
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, callbacks
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
)
from skimage.transform import rotate
import os
import warnings
warnings.filterwarnings('ignore')
tf.get_logger().setLevel('ERROR')

CLASS_NAMES = ['Benign', 'Malignant']


# DATA AUGMENTATION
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

def apply_augmentation(image):
    aug_image = augment_rotation(image)
    aug_image = augment_brightness_contrast(aug_image)
    return aug_image

def augment_dataset(images, labels, augmentation_factor=2):
    augmented_images = [images]
    augmented_labels = [labels]
    for _ in range(augmentation_factor):
        aug_batch = np.array([apply_augmentation(img) for img in images])
        augmented_images.append(aug_batch)
        augmented_labels.append(labels)
    return np.concatenate(augmented_images), np.concatenate(augmented_labels)


# CNN ARCHITECTURES
def create_simple_cnn(input_shape=(28, 28, 1)):
    model = models.Sequential([
        layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=input_shape),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        layers.Dense(64, activation='relu'),
        layers.Dense(1, activation='sigmoid')
    ])
    return model

def create_complex_cnn(input_shape=(28, 28, 1)):
    model = models.Sequential([
        # Block 1
        layers.Conv2D(32, (3, 3), padding='same', input_shape=input_shape),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(32, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 2
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.Conv2D(64, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Block 3
        layers.Conv2D(128, (3, 3), padding='same'),
        layers.BatchNormalization(),
        layers.Activation('relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Dropout(0.25),
        
        # Classifier
        layers.Flatten(),
        layers.Dense(256, activation='relu'),
        layers.BatchNormalization(),
        layers.Dropout(0.5),
        layers.Dense(128, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    return model


# MAIN FUNCTION
def run_cnn_experiments(train_images, val_images, test_images,
                        train_labels, val_labels, test_labels):
    
    np.random.seed(42)
    tf.random.set_seed(42)
    output_dir = 'B'
    os.makedirs(output_dir, exist_ok=True)
    
    # Data Preparation
    print("\n[CNN] Preparing data...")
    
    # Augmentation
    train_images_aug, train_labels_aug = augment_dataset(train_images, train_labels)
    print(f" Augmented samples: {len(train_images_aug)}")
    
    # Preprocessing for CNN
    def preprocess(images):
        images = images.astype(np.float32) / 255.0
        return np.expand_dims(images, axis=-1)
    
    X_train_aug = preprocess(train_images_aug)
    X_train_noaug = preprocess(train_images)
    X_val = preprocess(val_images)
    X_test = preprocess(test_images)
    
    print(f" Input shape: {X_train_aug.shape[1:]}")
    
    # Experiment Definitions
    EXPERIMENTS = [
        {'name': 'Baseline (Complex+Aug+40ep)', 'model': 'Complex', 'use_aug': True, 'epochs': 40, 'category': 'Baseline'},
        {'name': 'Simple Model', 'model': 'Simple', 'use_aug': True, 'epochs': 40, 'category': 'Model Complexity'},
        {'name': 'Without Augmentation', 'model': 'Complex', 'use_aug': False, 'epochs': 40, 'category': 'Data Augmentation'},
        {'name': '10 Epochs', 'model': 'Complex', 'use_aug': True, 'epochs': 10, 'category': 'Training Budget'},
        {'name': '20 Epochs', 'model': 'Complex', 'use_aug': True, 'epochs': 20, 'category': 'Training Budget'},
        {'name': '30 Epochs', 'model': 'Complex', 'use_aug': True, 'epochs': 30, 'category': 'Training Budget'},
    ]
    
    def compute_class_weights(y):
        n_samples = len(y)
        class_counts = np.bincount(y)
        weights = n_samples / (2 * class_counts)
        return {0: weights[0], 1: weights[1]}
    
    def train_model(exp):
        # Get data
        if exp['use_aug']:
            X_tr, y_tr = X_train_aug, train_labels_aug
        else:
            X_tr, y_tr = X_train_noaug, train_labels
        
        # Create model
        if exp['model'] == 'Simple':
            model = create_simple_cnn()
        else:
            model = create_complex_cnn()
        
        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        #Callback
        lr_scheduler = callbacks.ReduceLROnPlateau(
        monitor='val_loss', factor=0.5, patience=5, min_lr=1e-6, verbose=0)
       
        # Train
        class_weights = compute_class_weights(y_tr)
        history = model.fit(
            X_tr, y_tr,
            epochs=exp['epochs'],
            batch_size=16,
            validation_data=(X_val, val_labels),
            class_weight=class_weights,
            callbacks=[lr_scheduler],
            verbose=2
        )
        
        return model, history.history
    
    # Run Experiments
    print("\n[CNN] Running experiments...")
    all_results = {}
    
    for exp in EXPERIMENTS:
        print(f"\n  >>> {exp['name']} ({exp['epochs']} epochs)")
        
        model, history = train_model(exp)
        
        y_pred_proba = model.predict(X_test, verbose=0).flatten()
        y_pred = (y_pred_proba > 0.5).astype(int)
        
        results = {
            'accuracy': accuracy_score(test_labels, y_pred),
            'precision': precision_score(test_labels, y_pred, zero_division=0),
            'recall': recall_score(test_labels, y_pred, zero_division=0),
            'f1': f1_score(test_labels, y_pred, zero_division=0),
            'y_pred': y_pred,
            'history': history
        }
        all_results[exp['name']] = results
        
        print(f"Acc: {results['accuracy']:.4f}, F1: {results['f1']:.4f}")
    
    # Generate Training Curves
    print("\n[CNN] Generating training curves...")
    
    key_experiments = ['Baseline (Complex+Aug+40ep)', 'Simple Model', 'Without Augmentation', '30 Epochs']
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('CNN Training Curves', fontsize=14, fontweight='bold')
    
    for idx, exp_name in enumerate(key_experiments):
        ax = axes[idx // 2, idx % 2]
        history = all_results[exp_name]['history']
        
        epochs_range = range(1, len(history['loss']) + 1)
        
        # Loss
        ax.plot(epochs_range, history['loss'], 'r-', label='Train Loss', linewidth=2)
        ax.plot(epochs_range, history['val_loss'], 'b-', label='Val Loss', linewidth=2)
        
        # Accuracy 
        ax2 = ax.twinx()
        ax2.plot(epochs_range, history['accuracy'], 'r--', label='Train Acc', linewidth=1.5, alpha=0.7)
        ax2.plot(epochs_range, history['val_accuracy'], 'b--', label='Val Acc', linewidth=1.5, alpha=0.7)
        ax2.set_ylabel('Accuracy')
        ax2.set_ylim(0.4, 1.0)
        
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.set_title(exp_name)
        ax.legend(loc='upper right', fontsize=8)
        ax2.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cnn_training_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved: {output_dir}/cnn_training_curves.png")
    
    # Ablation Comparison
    print("[CNN] Generating ablation comparison...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('CNN Ablation Study', fontsize=14, fontweight='bold')
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1']
    x = np.arange(len(metrics))
    width = 0.35
    
    # Model Complexity
    ax = axes[0]
    for i, (name, color) in enumerate([('Baseline (Complex+Aug+40ep)', '#2E86AB'), ('Simple Model', '#E94F37')]):
        values = [all_results[name][m] for m in metrics]
        ax.bar(x + i*width - width/2, values, width, label=name.split()[0], color=color, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('1. Model Complexity')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Data Augmentation
    ax = axes[1]
    for i, (name, color) in enumerate([('Without Augmentation', '#E94F37'), ('Baseline (Complex+Aug+40ep)', '#2E86AB')]):
        values = [all_results[name][m] for m in metrics]
        label = 'Without Aug' if 'Without' in name else 'With Aug'
        ax.bar(x + i*width - width/2, values, width, label=label, color=color, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('2. Data Augmentation')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Training Budget
    ax = axes[2]
    budget_names = ['10 Epochs', '20 Epochs', '30 Epochs', 'Baseline (Complex+Aug+40ep)']
    budget_labels = ['10ep', '20ep', '30ep', '40ep']
    for i, (name, label) in enumerate(zip(budget_names, budget_labels)):
        values = [all_results[name][m] for m in metrics]
        ax.bar(x + i*width - 1.5*width, values, width, label=label, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('3. Training Budget (Epochs)')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/cnn_ablation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Saved: {output_dir}/cnn_ablation_comparison.png")
    
    # Print Summary
    print("\n[CNN] Results Summary:")
    print("-" * 70)
    print(f"{'Experiment':<30} {'Acc':>10} {'Prec':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 70)
    for exp in EXPERIMENTS:
        r = all_results[exp['name']]
        print(f"{exp['name']:<30} {r['accuracy']:>10.4f} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f}")
    
    # Return baseline results for comparison
    baseline = all_results['Baseline (Complex+Aug+40ep)']
    return {
        'accuracy': baseline['accuracy'],
        'precision': baseline['precision'],
        'recall': baseline['recall'],
        'f1': baseline['f1']
    }
