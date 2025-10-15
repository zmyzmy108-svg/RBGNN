import torch
from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.transforms import NormalizeFeatures

def get_dataset(data_dir, dataset_name, args):
    """Load dataset"""
    if dataset_name == "MUTAG":
        dataset = TUDataset(root=data_dir, name='MUTAG', transform=NormalizeFeatures())
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")
    
    return dataset

def get_dataloader(dataset, dataset_name, batch_size, data_split_ratio=[0.6, 0.2, 0.2], seed=42):
    """Create train/val/test dataloaders"""
    torch.manual_seed(seed)
    
    # Shuffle dataset
    dataset = dataset.shuffle()
    
    # Split dataset
    train_size = int(len(dataset) * data_split_ratio[0])
    val_size = int(len(dataset) * data_split_ratio[1])
    test_size = len(dataset) - train_size - val_size
    
    train_dataset = dataset[:train_size]
    val_dataset = dataset[train_size:train_size + val_size]
    test_dataset = dataset[train_size + val_size:]
    
    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return {
        'train': train_loader,
        'eval': val_loader,
        'test': test_loader
    }