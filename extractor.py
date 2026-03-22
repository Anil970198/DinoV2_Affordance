import torch
from transformers import AutoImageProcessor, AutoModel
from PIL import Image

class Dinov2Extractor:
    def __init__(self, model_size="vits14"):
        """
        Initializes the DINOv2 Extractor using Hugging Face Transformers.
        """
        print(f"Loading DINOv2 {model_size} from Hugging Face...")
        # Use MPS for Mac since the user is on a Mac OS.
        if torch.cuda.is_available():
            self.device = torch.device('cuda')
        elif torch.backends.mps.is_available():
            self.device = torch.device('mps')
        else:
            self.device = torch.device('cpu')
            
        print(f"Using device: {self.device}")
        
        hf_model_name = "facebook/dinov2-small"
        if model_size == "vitb14": hf_model_name = "facebook/dinov2-base"
        elif model_size == "vitl14": hf_model_name = "facebook/dinov2-large"
        
        self.processor = AutoImageProcessor.from_pretrained(hf_model_name)
        self.model = AutoModel.from_pretrained(hf_model_name).to(self.device).eval()
        
    def load_and_preprocess(self, image_path):
        """
        Loads an image and pads/crops it to a multiple of 14 for DINOv2 patch size.
        """
        img = Image.open(image_path).convert('RGB')
        
        # Make dimensions multiples of 14
        w, h = img.size
        new_w = w - (w % 14)
        new_h = h - (h % 14)
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
        
        # Prevent Hugging Face processor from downsampling to 224x224
        inputs = self.processor(images=img, return_tensors="pt", do_resize=False, do_center_crop=False)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        return img, inputs
        
    def extract_patch_tokens(self, inputs):
        """
        Runs the forward pass and extracts the spatial patch tokens.
        """
        with torch.no_grad():
            outputs = self.model(**inputs)
            # First token is CLS token. The rest are patch tokens.
            patch_tokens = outputs.last_hidden_state[:, 1:, :]
            
        return patch_tokens

if __name__ == "__main__":
    extractor = Dinov2Extractor()
    print("DINOv2 extractor successfully initialized!")
