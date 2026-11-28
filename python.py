
import cv2
import matplotlib.pyplot as plt
import numpy as np
from skimage import data, img_as_float
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.restoration import denoise_wavelet
from skimage.util import random_noise

original_image = img_as_float(data.camera())


sigma = 0.08
noisy_image = random_noise(original_image, mode='gaussian', var=sigma**2)

denoised_image = denoise_wavelet(
    noisy_image,
    wavelet='sym4',  
    mode='soft',
    method='BayesShrink',  
    rescale_sigma=True,
)

psnr_noisy = psnr(original_image, noisy_image)
psnr_denoised = psnr(original_image, denoised_image)

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(original_image, cmap='gray')
axes[0].set_title('1. Original Image')
axes[0].axis('off')

axes[1].imshow(noisy_image, cmap='gray')
axes[1].set_title(f'2. Noisy Image\nPSNR: {psnr_noisy:.2f} dB')
axes[1].axis('off')

axes[2].imshow(denoised_image, cmap='gray')
axes[2].set_title(f'3. Wavelet Denoised (sym4)\nPSNR: {psnr_denoised:.2f} dB')
axes[2].axis('off')

plt.tight_layout()
plt.show()