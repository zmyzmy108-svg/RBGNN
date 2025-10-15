from .RSCR import RSCRNet

class GNNNets:
    """Wrapper class for GNN models"""
    
    @staticmethod
    def __call__(input_dim, hidden_dim, num_classes, model_args):
        """Factory method to create the appropriate model based on model_name"""
        model_name = getattr(model_args, 'model_name', 'RSCR')
        
        if model_name == 'RSCR':
            return RSCRNet(input_dim, hidden_dim, num_classes, model_args)
        else:
            raise ValueError(f"Unknown model: {model_name}")