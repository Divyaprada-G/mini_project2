import logging
import os
from datetime import datetime
import json

LOG_DIR = "logs"
if not os.path.exists(LOG_DIR):
    os.makedirs(LOG_DIR)

class UserInteractionLogger:
    """Custom logger for tracking user interactions and predictions."""
    
    def __init__(self, log_file=None):
        if log_file is None:
            log_file = os.path.join(LOG_DIR, f"user_interactions_{datetime.now().strftime('%Y%m%d')}.log")
        
        self.logger = logging.getLogger('UserInteractionLogger')
        self.logger.setLevel(logging.INFO)
        
        if not self.logger.handlers:
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(logging.INFO)
            
            formatter = logging.Formatter(
                '%(asctime)s - %(levelname)s - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(formatter)
            
            self.logger.addHandler(file_handler)
    
    def log_prediction(self, taluk, season, crop_type, ndvi_value, predicted_crop, 
                      confidence, prediction_method, user_name=None):
        """Log a crop prediction event."""
        log_data = {
            'event_type': 'PREDICTION',
            'user_name': user_name or 'Anonymous',
            'taluk': taluk,
            'season': season,
            'crop_type': crop_type,
            'ndvi_value': round(ndvi_value, 3),
            'predicted_crop': predicted_crop,
            'confidence': round(confidence, 2),
            'prediction_method': prediction_method,
            'timestamp': datetime.now().isoformat()
        }
        self.logger.info(json.dumps(log_data))
    
    def log_export(self, taluk, season, export_format, user_name=None):
        """Log an export event."""
        log_data = {
            'event_type': 'EXPORT',
            'user_name': user_name or 'Anonymous',
            'taluk': taluk,
            'season': season,
            'export_format': export_format,
            'timestamp': datetime.now().isoformat()
        }
        self.logger.info(json.dumps(log_data))
    
    def log_analysis_view(self, analysis_type, taluk, season, user_name=None):
        """Log when user views different analysis types."""
        log_data = {
            'event_type': 'ANALYSIS_VIEW',
            'user_name': user_name or 'Anonymous',
            'analysis_type': analysis_type,
            'taluk': taluk,
            'season': season,
            'timestamp': datetime.now().isoformat()
        }
        self.logger.info(json.dumps(log_data))
    
    def log_error(self, error_type, error_message, context=None):
        """Log an error event."""
        log_data = {
            'event_type': 'ERROR',
            'error_type': error_type,
            'error_message': error_message,
            'context': context or {},
            'timestamp': datetime.now().isoformat()
        }
        self.logger.error(json.dumps(log_data))

interaction_logger = UserInteractionLogger()
