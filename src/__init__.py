__all__ = [
    "TRAIN_TRANSFORMS",
    "VAL_TRANSFORMS",
    "WikiArtDataset",
    "create_dataloaders",
    "create_splits",
    "compute_class_weights",
    "compute_sample_weights",
    "denormalize_batch",
    "list_styles",
    "save_batch_preview",
    "split_samples_stratified",
    "summarize_split",
    "get_classifier",
    "set_backbone_trainable",
    "load_image",
    "run_style_transfer",
    "tensor_to_pil",
    "fine_tune_classifier",
    "train_model",
    "plot_training_curves",
    "set_seed",
    "analyze_image_sizes",
    "count_images_by_style",
    "plot_class_distribution",
    "plot_image_size_histograms",
    "plot_style_samples_grid",
    "run_eda",
    "suggest_imbalance_strategy",
]

_EXPORT_MAP = {
    "TRAIN_TRANSFORMS": ("src.dataset", "TRAIN_TRANSFORMS"),
    "VAL_TRANSFORMS": ("src.dataset", "VAL_TRANSFORMS"),
    "WikiArtDataset": ("src.dataset", "WikiArtDataset"),
    "create_dataloaders": ("src.dataset", "create_dataloaders"),
    "create_splits": ("src.dataset", "create_splits"),
    "compute_class_weights": ("src.dataset", "compute_class_weights"),
    "compute_sample_weights": ("src.dataset", "compute_sample_weights"),
    "denormalize_batch": ("src.dataset", "denormalize_batch"),
    "list_styles": ("src.dataset", "list_styles"),
    "save_batch_preview": ("src.dataset", "save_batch_preview"),
    "split_samples_stratified": ("src.dataset", "split_samples_stratified"),
    "summarize_split": ("src.dataset", "summarize_split"),
    "get_classifier": ("src.model", "get_classifier"),
    "set_backbone_trainable": ("src.model", "set_backbone_trainable"),
    "load_image": ("src.nst", "load_image"),
    "run_style_transfer": ("src.nst", "run_style_transfer"),
    "tensor_to_pil": ("src.nst", "tensor_to_pil"),
    "fine_tune_classifier": ("src.train", "fine_tune_classifier"),
    "train_model": ("src.train", "train_model"),
    "plot_training_curves": ("src.utils", "plot_training_curves"),
    "set_seed": ("src.utils", "set_seed"),
    "analyze_image_sizes": ("src.eda", "analyze_image_sizes"),
    "count_images_by_style": ("src.eda", "count_images_by_style"),
    "plot_class_distribution": ("src.eda", "plot_class_distribution"),
    "plot_image_size_histograms": ("src.eda", "plot_image_size_histograms"),
    "plot_style_samples_grid": ("src.eda", "plot_style_samples_grid"),
    "run_eda": ("src.eda", "run_eda"),
    "suggest_imbalance_strategy": ("src.eda", "suggest_imbalance_strategy"),
}


def __getattr__(name):
    if name not in _EXPORT_MAP:
        raise AttributeError(f"module 'src' has no attribute '{name}'")
    module_name, attr_name = _EXPORT_MAP[name]
    module = __import__(module_name, fromlist=[attr_name])
    value = getattr(module, attr_name)
    globals()[name] = value
    return value
