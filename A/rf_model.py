import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score
)
from skimage.feature import hog
from skimage.transform import rotate
from sklearn.preprocessing import StandardScaler
import os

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


# FEATURE EXTRACTION
def extract_hog_features(images):
    hog_features = []
    for img in images:
        img_normalized = img.astype(np.float32) / 255.0
        features = hog(img_normalized, orientations=9, pixels_per_cell=(4, 4),
                      cells_per_block=(2, 2), visualize=False, feature_vector=True)
        hog_features.append(features)
    return np.array(hog_features)

def extract_raw_features(images):
    return images.reshape(images.shape[0], -1).astype(np.float32) / 255.0


# MODEL CONFIGURATIONS
MODEL_CONFIGS = {
    'Simple': {
        'n_estimators': 50, 'max_depth': 3, 'min_samples_split': 10,
        'min_samples_leaf': 5, 'max_features': 'sqrt',
        'class_weight': 'balanced', 'random_state': 42
    },
    'Complex': {
        'n_estimators': 200, 'max_depth': 15, 'min_samples_split': 2,
        'min_samples_leaf': 1, 'max_features': 'sqrt',
        'class_weight': 'balanced', 'random_state': 42
    }
}

# MAIN FUNCTION
def run_rf_experiments(train_images, val_images, test_images,
                       train_labels, val_labels, test_labels):
    
    np.random.seed(42)
    output_dir = 'A'
    os.makedirs(output_dir, exist_ok=True)
    
    # Data Preparation
    print("\n[RF] Preparing data...")
    
    # Augmentation
    train_images_aug, train_labels_aug = augment_dataset(train_images, train_labels)
    print(f"Augmented samples: {len(train_images_aug)}")
    
    # Feature extraction
    print("Extracting features...")
    
    # Raw features
    X_train_raw = extract_raw_features(train_images)
    X_test_raw = extract_raw_features(test_images)
    scaler_raw = StandardScaler()
    X_train_raw_scaled = scaler_raw.fit_transform(X_train_raw)
    X_test_raw_scaled = scaler_raw.transform(X_test_raw)
    
    # HOG features (with augmentation)
    X_train_hog_aug = extract_hog_features(train_images_aug)
    X_val_hog = extract_hog_features(val_images)
    X_test_hog = extract_hog_features(test_images)
    scaler_hog = StandardScaler()
    X_train_hog = scaler_hog.fit_transform(X_train_hog_aug)
    X_val_hog = scaler_hog.transform(X_val_hog)
    X_test_hog = scaler_hog.transform(X_test_hog)
    
    # HOG features (without augmentation)
    X_train_hog_noaug = extract_hog_features(train_images)
    scaler_hog_noaug = StandardScaler()
    X_train_hog_noaug_scaled = scaler_hog_noaug.fit_transform(X_train_hog_noaug)
    
    print(f" HOG features dimension: {X_train_hog.shape[1]}")
    
    # Experiment Definitions
    EXPERIMENTS = [
        {'name': 'Baseline (Complex+HOG+Aug)', 'model': 'Complex', 'use_hog': True, 'use_aug': True, 'sample_ratio': 1.0, 'category': 'Baseline'},
        {'name': 'Simple Model', 'model': 'Simple', 'use_hog': True, 'use_aug': True, 'sample_ratio': 1.0, 'category': 'Model Complexity'},
        {'name': 'Without HOG (Raw)', 'model': 'Complex', 'use_hog': False, 'use_aug': False, 'sample_ratio': 1.0, 'category': 'Feature Engineering'},
        {'name': 'HOG without Aug', 'model': 'Complex', 'use_hog': True, 'use_aug': False, 'sample_ratio': 1.0, 'category': 'Feature Engineering'},
        {'name': '25% Training Data', 'model': 'Complex', 'use_hog': True, 'use_aug': True, 'sample_ratio': 0.25, 'category': 'Training Budget'},
        {'name': '50% Training Data', 'model': 'Complex', 'use_hog': True, 'use_aug': True, 'sample_ratio': 0.50, 'category': 'Training Budget'},
        {'name': '75% Training Data', 'model': 'Complex', 'use_hog': True, 'use_aug': True, 'sample_ratio': 0.75, 'category': 'Training Budget'},
    ]
    
    def get_data(exp):
        if exp['use_hog']:
            if exp['use_aug']:
                X_tr, y_tr = X_train_hog.copy(), train_labels_aug.copy()
            else:
                X_tr, y_tr = X_train_hog_noaug_scaled.copy(), train_labels.copy()
            X_te = X_test_hog
        else:
            X_tr, y_tr = X_train_raw_scaled.copy(), train_labels.copy()
            X_te = X_test_raw_scaled
        
        if exp['sample_ratio'] < 1.0:
            n = int(len(X_tr) * exp['sample_ratio'])
            idx = np.random.choice(len(X_tr), n, replace=False)
            X_tr, y_tr = X_tr[idx], y_tr[idx]
        
        return X_tr, y_tr, X_te
    
    # Run Experiments
    print("\n[RF] Running experiments...")
    all_results = {}
    
    for exp in EXPERIMENTS:
        print(f"\n  >>> {exp['name']}")
        X_tr, y_tr, X_te = get_data(exp)
        
        model = RandomForestClassifier(**MODEL_CONFIGS[exp['model']])
        model.fit(X_tr, y_tr)
        
        y_pred = model.predict(X_te)
        
        results = {
            'accuracy': accuracy_score(test_labels, y_pred),
            'precision': precision_score(test_labels, y_pred, zero_division=0),
            'recall': recall_score(test_labels, y_pred, zero_division=0),
            'f1': f1_score(test_labels, y_pred, zero_division=0),
            'y_pred': y_pred,
            'X_train': X_tr, 'y_train': y_tr, 'model': model
        }
        all_results[exp['name']] = results
        
        print(f"Acc: {results['accuracy']:.4f}, F1: {results['f1']:.4f}")
    
    # Generate Learning Curves
    print("\n[RF] Generating learning curves...")
    
    key_experiments = [
    {'name': 'Baseline (Complex+HOG+Aug)', 'model': 'Complex', 'use_hog': True, 'use_aug': True, 'sample_ratio': 1.0},
    {'name': 'Simple Model', 'model': 'Simple', 'use_hog': True, 'use_aug': True, 'sample_ratio': 1.0},
    {'name': 'Without HOG (Raw)', 'model': 'Complex', 'use_hog': False, 'use_aug': False, 'sample_ratio': 1.0},
    {'name': 'HOG without Aug', 'model': 'Complex', 'use_hog': True, 'use_aug': False, 'sample_ratio': 1.0},
]
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('Random Forest Learning Curves', fontsize=14, fontweight='bold')
    
    for idx, exp in enumerate(key_experiments):
        ax = axes[idx // 2, idx % 2]
        X_tr, y_tr, _ = get_data(exp)
        
        model = RandomForestClassifier(**MODEL_CONFIGS[exp['model']])
        train_sizes, train_scores, cv_scores = learning_curve(
            model, X_tr, y_tr, train_sizes=np.linspace(0.1, 1.0, 10),
            cv=5, scoring='accuracy', n_jobs=-1, random_state=42
        )
        
        ax.plot(train_sizes, np.mean(train_scores, axis=1), 'o-', color='#E94F37', label='Train', linewidth=2)
        ax.fill_between(train_sizes, np.mean(train_scores, axis=1) - np.std(train_scores, axis=1),
                       np.mean(train_scores, axis=1) + np.std(train_scores, axis=1), alpha=0.15, color='#E94F37')
        ax.plot(train_sizes, np.mean(cv_scores, axis=1), 'o-', color='#2E86AB', label='CV', linewidth=2)
        ax.fill_between(train_sizes, np.mean(cv_scores, axis=1) - np.std(cv_scores, axis=1),
                       np.mean(cv_scores, axis=1) + np.std(cv_scores, axis=1), alpha=0.15, color='#2E86AB')
        
        ax.set_xlabel('Training Examples')
        ax.set_ylabel('Score')
        ax.set_title(exp['name'])
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0.5, 1.05)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/rf_learning_curves.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/rf_learning_curves.png")
    
    # Ablation Comparison
    print("[RF] Generating ablation comparison...")
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    fig.suptitle('Random Forest Ablation Study', fontsize=14, fontweight='bold')
    
    metrics = ['accuracy', 'precision', 'recall', 'f1']
    metric_labels = ['Accuracy', 'Precision', 'Recall', 'F1']
    x = np.arange(len(metrics))
    width = 0.35
    
    # Model Complexity
    ax = axes[0]
    for i, (name, color) in enumerate([('Baseline (Complex+HOG+Aug)', '#2E86AB'), ('Simple Model', '#E94F37')]):
        values = [all_results[name][m] for m in metrics]
        ax.bar(x + i*width - width/2, values, width, label=name.split()[0], color=color, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('1. Model Complexity')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend()
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Feature Engineering
    ax = axes[1]
    for i, (name, color) in enumerate([('Without HOG (Raw)', '#E94F37'), ('HOG without Aug', '#F4A261'), ('Baseline (Complex+HOG+Aug)', '#2E86AB')]):
        values = [all_results[name][m] for m in metrics]
        label = name.split('(')[0].strip() if '(' in name else name
        ax.bar(x + i*width - width, values, width, label=label, color=color, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('2. Feature Engineering')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    # Training Budget
    ax = axes[2]
    budget_names = ['25% Training Data', '50% Training Data', '75% Training Data', 'Baseline (Complex+HOG+Aug)']
    budget_labels = ['25%', '50%', '75%', '100%']
    for i, (name, label) in enumerate(zip(budget_names, budget_labels)):
        values = [all_results[name][m] for m in metrics]
        ax.bar(x + i*width - 1.5*width, values, width, label=label, alpha=0.8)
    ax.set_ylabel('Score')
    ax.set_title('3. Training Budget')
    ax.set_xticks(x)
    ax.set_xticklabels(metric_labels, rotation=45)
    ax.legend(fontsize=8)
    ax.set_ylim(0, 1.1)
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/rf_ablation_comparison.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {output_dir}/rf_ablation_comparison.png")
    
    # Print Summary
    print("\n[RF] Results Summary:")
    print("-" * 80)
    print(f"{'Experiment':<30} {'Acc':>10} {'Prec':>10} {'Recall':>10} {'F1':>10} ")
    print("-" * 80)
    for exp in EXPERIMENTS:
        r = all_results[exp['name']]
        print(f"{exp['name']:<30} {r['accuracy']:>10.4f} {r['precision']:>10.4f} {r['recall']:>10.4f} {r['f1']:>10.4f}")
    
    # Return baseline results for comparison
    baseline = all_results['Baseline (Complex+HOG+Aug)']
    return {
        'accuracy': baseline['accuracy'],
        'precision': baseline['precision'],
        'recall': baseline['recall'],
        'f1': baseline['f1']
    }
