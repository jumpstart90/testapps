import os
import numpy as np
import urllib.request
from scipy import io as sio
from pathlib import Path

DATASETS_CONFIG = {
    'PaviaC': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/e/e3/Pavia.mat', 
                 'http://www.ehu.eus/ccwintco/uploads/5/53/Pavia_gt.mat'],
        'img': 'Pavia.mat',
        'gt': 'Pavia_gt.mat'
    },
    'PaviaU': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/e/ee/PaviaU.mat',
                 'http://www.ehu.eus/ccwintco/uploads/5/50/PaviaU_gt.mat'],
        'img': 'PaviaU.mat',
        'gt': 'PaviaU_gt.mat'
    },
    'KSC': {
        'urls': ['http://www.ehu.es/ccwintco/uploads/2/26/KSC.mat',
                 'http://www.ehu.es/ccwintco/uploads/a/a6/KSC_gt.mat'],
        'img': 'KSC.mat',
        'gt': 'KSC_gt.mat'
    },
    'IndianPines': {
        'urls': ['http://www.ehu.eus/ccwintco/uploads/6/67/Indian_pines_corrected.mat',
                 'http://www.ehu.eus/ccwintco/uploads/c/c4/Indian_pines_gt.mat'],
        'img': 'Indian_pines_corrected.mat',
        'gt': 'Indian_pines_gt.mat'
    },
    'Botswana': {
        'urls': ['http://www.ehu.es/ccwintco/uploads/7/72/Botswana.mat',
                 'http://www.ehu.es/ccwintco/uploads/5/58/Botswana_gt.mat'],
        'img': 'Botswana.mat',
        'gt': 'Botswana_gt.mat',
    }
}

class DatasetLoader:
    def __init__(self, dataset_dir='./hyperspectral_app/datasets'):
        self.dataset_dir = Path(dataset_dir)
        self.dataset_dir.mkdir(parents=True, exist_ok=True)
    
    def download_dataset(self, dataset_name, progress_callback=None):
        """Download dataset from configured URLs"""
        if dataset_name not in DATASETS_CONFIG:
            raise ValueError(f"Dataset {dataset_name} not found in config")
        
        config = DATASETS_CONFIG[dataset_name]
        dataset_path = self.dataset_dir / dataset_name
        dataset_path.mkdir(exist_ok=True)
        
        downloaded_files = []
        for i, url in enumerate(config['urls']):
            filename = config['img'] if i == 0 else config['gt']
            filepath = dataset_path / filename
            
            if not filepath.exists():
                if progress_callback:
                    progress_callback(f"Downloading {filename}...")
                urllib.request.urlretrieve(url, filepath)
            
            downloaded_files.append(filepath)
        
        return downloaded_files[0], downloaded_files[1]
    
    def load_dataset(self, dataset_name=None, img_path=None, gt_path=None):
        """Load dataset from disk or download if needed"""
        if dataset_name:
            # Download or load from pre-configured dataset
            img_file, gt_file = self.download_dataset(dataset_name)
        elif img_path and gt_path:
            # Load from custom uploaded files
            img_file = Path(img_path)
            gt_file = Path(gt_path)
        else:
            raise ValueError("Either dataset_name or both img_path and gt_path must be provided")
        
        # Load .mat files
        img_data = sio.loadmat(str(img_file))
        gt_data = sio.loadmat(str(gt_file))
        
        # Extract the actual arrays (mat files contain metadata)
        img_key = [k for k in img_data.keys() if not k.startswith('__')][0]
        gt_key = [k for k in gt_data.keys() if not k.startswith('__')][0]
        
        img = img_data[img_key]
        gt = gt_data[gt_key]
        
        return img, gt
    
    def get_available_datasets(self):
        """Return list of available pre-configured datasets"""
        return list(DATASETS_CONFIG.keys())
