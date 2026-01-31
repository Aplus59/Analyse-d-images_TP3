import cv2 as cv
import sys
from matplotlib import pyplot as plt 
import numpy as np
import math


# E1:
def transpose(img):
    height, width = img.shape
    img_r = np.zeros((height, width), dtype=float)
    for i in range(width):
        for j in range(height):
            img_r[i][j] = img[j][i]
    plt.title('avant transpose')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show() 

    plt.title('apres transpose')
    plt.imshow(img_r, cmap='gray')
    plt.axis('off')
    plt.show() 

img = cv.imread(r"bin\camera.png",cv.IMREAD_GRAYSCALE)
transpose(img)

#E2:
def interpolate_nearest(img, x, y):
    height, width = img.shape
    xi = round(x)
    yi = round(y)
    if xi < 0 or xi >= width or yi < 0 or yi >= height:
        return 0
    return img[yi, xi]



def expand(img, scale, fonction):
    plt.title('avant expand')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show()

    height, width = img.shape
    height_s = int(height * scale)
    width_s  = int(width * scale)

    img_t = np.zeros((height_s, width_s), img.dtype)

    for i in range(height_s):        
        for j in range(width_s):     
            x = j / scale            
            y = i / scale            
            val = fonction(img, x, y)
            img_t[i, j] = np.clip(val, 0, 255)

    print("height, width :", height, width)
    print(f"height_s, width_s :" ,fonction.__name__, height_s, width_s)

    plt.title('apres expand')
    plt.imshow(img_t, cmap='gray')
    plt.axis('off')
    plt.show()

img = cv.imread(r"bin\camera.png",cv.IMREAD_GRAYSCALE)
expand(img, 2, interpolate_nearest)

#E3

def interpolate_bilinear(image, x, y):
    height, width = image.shape[:2]
    if x < 0 or x > (width - 1) or y < 0 or y > (height - 1):
        return 0.0
    x1 = int(np.floor(x))
    y1 = int(np.floor(y))
    x2 = x1 + 1 if (x1 + 1) < width else x1
    y2 = y1 + 1 if (y1 + 1) < height else y1
    if x1 == x2 and y1 == y2:
        return float(image[y1, x1])

    alpha = x - x1    
    beta  = y - y1  
    f11 = float(image[y1, x1])
    f21 = float(image[y1, x2])
    f12 = float(image[y2, x1])
    f22 = float(image[y2, x2])

    f_x_y1 = (1 - alpha) * f11 + alpha * f21
    f_x_y2 = (1 - alpha) * f12 + alpha * f22
    f_xy = (1 - beta) * f_x_y1 + beta * f_x_y2

    return f_xy

expand(img, 4, interpolate_bilinear)

def rotate(img, angle, interpolation):
    plt.title('avant rotation')
    plt.imshow(img, cmap='gray')
    plt.axis('off')
    plt.show()

    height, width = img.shape
    img_r = np.zeros_like(img)
    theta = math.radians(angle)
    cos_t = math.cos(theta)
    sin_t = math.sin(theta)

    cx = (width - 1) / 2
    cy = (height - 1) / 2

    for i in range(height):       
        for j in range(width):    
            x = cos_t * (j - cx) + sin_t * (i - cy) + cx
            y = -sin_t * (j - cx) + cos_t * (i - cy) + cy
            img_r[i, j] = interpolation(img, x, y)
            

    plt.title('apres rotation')
    plt.imshow(img_r, cmap='gray')
    plt.axis('off')
    plt.show()
    return img_r

rotate(img, 50, interpolate_nearest)
rotate(img, 50, interpolate_bilinear)
