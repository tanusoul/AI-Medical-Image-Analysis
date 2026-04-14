import cv2
import matplotlib.pyplot as plt

# change path if needed
image_path = "data/chest_xray/test/PNEUMONIA/person99_bacteria_474.jpeg"

img = cv2.imread(image_path)

plt.imshow(img)
plt.title("Sample X-ray Image")
plt.axis('off')
plt.show()