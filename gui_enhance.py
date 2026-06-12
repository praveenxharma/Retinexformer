import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from skimage import img_as_ubyte
import os
import argparse

# Import from basicsr
from basicsr.models import create_model
from basicsr.utils.options import parse

# Import utils from Enhancement
import sys
sys.path.append('Enhancement')
import utils

class ImageEnhancerGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("RetinexFormer Image Enhancer")
        self.root.geometry("1000x700")

        # Load model
        self.load_model()

        # GUI elements
        self.create_widgets()

        # Image variables
        self.original_image = None
        self.enhanced_image = None
        self.original_photo = None
        self.enhanced_photo = None

    def load_model(self):
        # Parse options
        opt_path = 'Options/RetinexFormer_LOL_v1.yml'
        opt = parse(opt_path, is_train=False)
        opt['num_gpu'] = 0  # Force CPU
        opt['dist'] = False

        # Create model
        self.model = create_model(opt).net_g
        self.model.eval()

        # Load weights
        weights_path = 'pretrained_weights/LOL_v1.pth'
        checkpoint = torch.load(weights_path, map_location='cpu')
        if 'params' in checkpoint:
            self.model.load_state_dict(checkpoint['params'])
        else:
            new_checkpoint = {}
            for k, v in checkpoint.items():
                if k.startswith('module.'):
                    new_checkpoint[k[7:]] = v
                else:
                    new_checkpoint[k] = v
            self.model.load_state_dict(new_checkpoint)

        print("Model loaded successfully")

    def create_widgets(self):
        # Frame for buttons
        button_frame = tk.Frame(self.root)
        button_frame.pack(pady=10)

        # Select image button
        self.select_btn = tk.Button(button_frame, text="Select Image", command=self.select_image)
        self.select_btn.pack(side=tk.LEFT, padx=10)

        # Enhance button
        self.enhance_btn = tk.Button(button_frame, text="Enhance Image", command=self.enhance_image, state=tk.DISABLED)
        self.enhance_btn.pack(side=tk.LEFT, padx=10)

        # Save button
        self.save_btn = tk.Button(button_frame, text="Save Enhanced", command=self.save_enhanced, state=tk.DISABLED)
        self.save_btn.pack(side=tk.LEFT, padx=10)

        # Frame for images
        image_frame = tk.Frame(self.root)
        image_frame.pack(expand=True, fill=tk.BOTH, padx=10, pady=10)

        # Original image
        original_frame = tk.Frame(image_frame)
        original_frame.pack(side=tk.LEFT, expand=True, fill=tk.BOTH)
        tk.Label(original_frame, text="Original Image").pack()
        self.original_label = tk.Label(original_frame)
        self.original_label.pack(expand=True, fill=tk.BOTH)

        # Enhanced image
        enhanced_frame = tk.Frame(image_frame)
        enhanced_frame.pack(side=tk.RIGHT, expand=True, fill=tk.BOTH)
        tk.Label(enhanced_frame, text="Enhanced Image").pack()
        self.enhanced_label = tk.Label(enhanced_frame)
        self.enhanced_label.pack(expand=True, fill=tk.BOTH)

    def select_image(self):
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff")]
        )
        if file_path:
            try:
                self.original_image = Image.open(file_path)
                self.display_image(self.original_image, self.original_label, 'original')
                self.enhance_btn.config(state=tk.NORMAL)
                self.save_btn.config(state=tk.DISABLED)
                self.enhanced_image = None
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load image: {str(e)}")

    def enhance_image(self):
        if self.original_image is None:
            return

        try:
            # Convert PIL to numpy
            img_np = np.array(self.original_image) / 255.0

            # Convert to torch tensor
            img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).float()
            input_tensor = img_tensor.unsqueeze(0)

            # Padding to multiples of 4
            factor = 4
            h, w = input_tensor.shape[2], input_tensor.shape[3]
            H = ((h + factor) // factor) * factor
            W = ((w + factor) // factor) * factor
            padh = H - h
            padw = W - w
            input_tensor = F.pad(input_tensor, (0, padw, 0, padh), 'reflect')

            # Run model
            with torch.no_grad():
                restored = self.model(input_tensor)
                restored = torch.clamp(restored, 0, 1)
                restored = restored[:, :, :h, :w]  # Remove padding

            # Convert back to numpy
            restored_np = restored.permute(0, 2, 3, 1).cpu().numpy()
            restored_np = img_as_ubyte(restored_np[0])

            # Convert to PIL
            self.enhanced_image = Image.fromarray(restored_np)
            self.display_image(self.enhanced_image, self.enhanced_label, 'enhanced')
            self.save_btn.config(state=tk.NORMAL)

        except Exception as e:
            messagebox.showerror("Error", f"Failed to enhance image: {str(e)}")

    def display_image(self, image, label, tag):
        # Resize for display
        display_size = (400, 400)
        image.thumbnail(display_size, Image.Resampling.LANCZOS)
        photo = ImageTk.PhotoImage(image)
        label.config(image=photo)
        label.image = photo

        if tag == 'original':
            self.original_photo = photo
        else:
            self.enhanced_photo = photo

    def save_enhanced(self):
        if self.enhanced_image is None:
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".png",
            filetypes=[("PNG files", "*.png"), ("JPEG files", "*.jpg"), ("All files", "*.*")]
        )
        if file_path:
            try:
                self.enhanced_image.save(file_path)
                messagebox.showinfo("Success", "Enhanced image saved successfully!")
            except Exception as e:
                messagebox.showerror("Error", f"Failed to save image: {str(e)}")

if __name__ == "__main__":
    root = tk.Tk()
    app = ImageEnhancerGUI(root)
    root.mainloop()