import cv2 as cv
import sys
from matplotlib import pyplot as plt
import numpy as np
import math
#E1: 
def meanFilter(img):
    height, width = img.shape
    for i in range(height):
        for j in range(width):
            temp = 0
            count = 0
            for k in range(max(0, i - 1), min(i + 2, height)):
                for l in range(max(0, j - 1), min(j + 2, height)):
                    temp += int(img[k][l])
                    count += 1            
            img[i][j] = temp / count
    plt.title('meanFilter')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show()  


img = cv.imread(r"bin\camera_bruit_poivre_et_sel.png",cv.IMREAD_GRAYSCALE)
meanFilter(img)

#E2:
import numpy as np

def reflect_index(x, n):
    if x < 0:
        return -x - 1
    if x >= n:
        return 2*n - x - 1
    return x


def mirror(img, pad=1):
    img = np.asarray(img)
    height, width = img.shape
    out = np.zeros((height + 2*pad, width + 2*pad), dtype=img.dtype)
    for i in range(height + 2*pad):
        for j in range(width + 2*pad):
            si = reflect_index(i - pad, height)
            sj = reflect_index(j - pad, width)
            out[i, j] = img[si, sj]
    return out


def convolution(img, noyaux):
    plt.title('avant Convo')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show() 

    img_pad = mirror(img)
    height_pad, width_pad = img_pad.shape
    img_out = np.zeros_like(img, dtype=float)
    for i in range(1, height_pad - 1):
        for j in range(1, width_pad - 1):
            temp = 0
            for k in range(3):
                for l in range(3):
                    temp += img_pad[i-1+k, j-1+l] * noyaux[k, l]
            img_out[i-1, j-1] = temp
    plt.title('Convo')
    plt.imshow(np.abs(img_out), cmap='gray')
    plt.axis('off')
    plt.show()


noyaux_m = [[1/9] * 3 for _ in range(3)]

a = [1,2,1]
b = [x*2 for x in a]
noyaux_t =  [a , b , a]
noyaux_g_3 = np.array([[x/16 for x in row] for row in noyaux_t])

#test padding
img = cv.imread(r"bin\camera.png",cv.IMREAD_GRAYSCALE)
plt.title('Avant Padding')
plt.imshow(np.abs(img), cmap='gray')
plt.axis('off')
plt.show()
img_pad = mirror(img,100)
plt.title('Apres Padding')
plt.imshow(np.abs(img_pad), cmap='gray')
plt.axis('off')
plt.show()


img = cv.imread(r"bin\camera_bruit_gaussien.png",cv.IMREAD_GRAYSCALE)

convolution(img, noyaux_g_3)

#E3:
def edgeSobel(img):
    a = np.array([[1],
               [2],
               [1]])
    b = np.array([[-1, 0, 1]])
    noyaux = a @ b
    convolution(img, noyaux)
edgeSobel(img)
#E4:
def bilateral_filter(img, sigma_s=3.0, sigma_r=25.0):
    radius = max(1, int(3 * sigma_s))
    kernel_size = 2*radius + 1

    img_pad = mirror(img, pad=radius).astype(np.float64)
    height, width = img.shape
    y, x = np.mgrid[-radius:radius+1, -radius:radius+1]
    spatial = np.exp(-(x**2 + y**2) / (2.0 * sigma_s**2))
    img_out = np.zeros((height, width), dtype=np.float64)

    for i in range(height):
        for j in range(width):
            p_val = img_pad[i + radius, j + radius]
            window = img_pad[i : i + kernel_size, j : j + kernel_size]  
            diff = window - p_val
            range_weights = np.exp(-(diff**2) / (2.0 * sigma_r**2))
            weights = spatial * range_weights
            wsum = weights.sum()
            if wsum == 0:
                img_out[i, j] = p_val
            else:
                img_out[i, j] = (weights * window).sum() / wsum

    img_out_uint8 = np.clip(img_out, 0, 255).astype(np.uint8)

    plt.title('Bilateral')
    plt.imshow(np.abs(img_out_uint8), cmap='gray')
    plt.axis('off')
    plt.show()

bilateral_filter(img)
#E5:
def median(img):
    height, width = img.shape
    plt.title('avant median')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show() 
    for i in range(height):
        for j in range(width):
            temp = []
            for k in range(max(0, i - 1), min(i + 2, height)):
                for l in range(max(0, j - 1), min(j + 2, width)):
                    temp.append(int(img[k][l]))
            img[i][j] = np.median(temp)
    plt.title('apres median')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show()  
img = cv.imread(r"bin\camera_bruit_poivre_et_sel.png",cv.IMREAD_GRAYSCALE)
median(img)
